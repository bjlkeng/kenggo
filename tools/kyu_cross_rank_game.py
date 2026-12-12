"""Play and verify one frozen cross-rank game with two KengGo players."""

import base64
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
from time import monotonic

import numpy as np

from kenggo.adjudication import adjudicate, adjudicate_empirical, judge_pass
from kenggo.calibration_matches import POLICY, choose_for_margin, verify_decision
from kenggo.checkpoints import file_hash, json_bytes, json_hash, read_json, save_json
from kenggo.go import Game, IllegalMove, PASS, digest, neighbors
from kenggo.katago_referee import _Budget, METHOD
from kenggo.match_sgf import export_match_sgf, replay_match_sgf
from kenggo.matches import MatchLimits
from kenggo.rollout_pilot import _native_prefix
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng
from kenggo.rollout_search import search_move
from kyu_gpu_engine import PROFILE_SHA256, gpu_referee
from kyu_gpu_move_probe import CHECKPOINT, CONFIG, CONFIG_PIN
from kyu_parallel_judge import AFFINITY, affinities

DEVICE = "NVIDIA GeForce RTX 3090"
LIMITS = MatchLimits()
EXPECTED_PASS_UNCERTAINTY = {"empirical_threshold_disagreement", "pending_administrative_cap",
                             "no_legal_nonpass_comparison"}
EXPECTED_UNRESOLVED_ENDINGS = {"cleanup_move_budget_exhausted", "cleanup_winner_disagreement",
                               "native_no_result", "empty_board_ending_unsupported"}
FILES = ("moves.jsonl", "game.json.gz", "match.sgf", "native.json")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _folder(run, slot):
    name = slot["id"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid scheduled game ID")
    return Path(run) / "games" / name


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return file_hash(path)


def _metadata(slot, freeze_pin):
    return {"id": slot["id"], "slot_sha256": json_hash(slot), "freeze_sha256": freeze_pin}


def _moves(game):
    return [[m.color, m.action] for m in game.moves]


def _native(referee, game):
    return _native_prefix(referee, {"slot": {"candidate_color": game.candidate_color},
                                    "state": {"moves": _moves(game)}})


def _verify_unresolved(game, referee):
    reason = game.outcome.reason
    if reason not in EXPECTED_UNRESOLVED_ENDINGS:
        raise ValueError("Ending referee failed: " + reason)
    evidence = json.loads(game.outcome.evidence)
    if (evidence["method"] != METHOD or evidence["profile_sha256"] != PROFILE_SHA256
            or evidence["snapshot"] != game.snapshot or evidence["status"] != "unresolved"
            or evidence["reason"] != reason or evidence["white_minus_black_halfpoints"] is not None
            or digest(evidence["original"]) != digest(game.action_record())):
        raise ValueError("Unresolved ending differs from its original game")
    runs = evidence["runs"]
    if reason == "empty_board_ending_unsupported":
        if runs or any(s != "." for s in game.position.board):
            raise ValueError("The unsupported empty ending has stones or cleanup moves")
        return
    visits = referee.settings["cleanup_visits"]
    if not 1 <= len(runs) <= len(visits) or [r["visits"] for r in runs] != visits[:len(runs)]:
        raise ValueError("Unresolved cleanup differs from the frozen visit budgets")
    limit = referee.settings["cleanup_move_limit"]
    budget = _Budget(referee.settings["limits"], referee._cpu)
    moves = _moves(game)
    for i, row in enumerate(runs):
        cleanup = row["cleanup"]
        if not 0 <= len(cleanup) <= limit:
            raise ValueError("Invalid unresolved cleanup length")
        state = referee._native_state(game, moves + cleanup, budget, {"calls": []})
        last = i == len(runs) - 1
        if last and reason == "cleanup_move_budget_exhausted":
            if len(cleanup) != limit or state["finished"] or row["terminal"] is not None:
                raise ValueError("Cleanup did not reach the unresolved move cap")
            return
        terminal = {k: v for k, v in state.items() if k != "legal_mask"}
        if not state["finished"] or terminal != row["terminal"]:
            raise ValueError("Unresolved native terminal differs from the saved cleanup")
        if last and reason == "native_no_result" and state["no_result"]:
            return
        if not state["scored"] or state["no_result"]:
            raise ValueError("Earlier cleanup did not finish with a score")
    if (reason != "cleanup_winner_disagreement" or len(runs) != len(visits)
            or referee._select_cleanup_score(runs) != (None, reason)):
        raise ValueError("Cleanup winners did not disagree at the frozen budgets")


def _evidence_pins(ending):
    empirical = ending.get("empirical")
    if empirical and empirical["status"] == "resolved":
        return {digest(json.loads(empirical["evidence"]))}
    return set()


def _score(game, stronger_color):
    if game.status != "resolved":
        return "U"
    outcome = game.outcome
    if not outcome or outcome.kind not in ("score", "empirical_score"):
        raise ValueError("Unexpected resolved self-play ending")
    score = outcome.white_minus_black_halfpoints
    winner = "W" if score > 0 else "B" if score < 0 else None
    if outcome.winner != winner:
        raise ValueError("Winner differs from the recorded score")
    if winner is None:
        return "D"
    return "W" if winner == stronger_color else "L"


def _progress(directory, stage, game):
    save_json(directory / "progress.json", {"stage": stage, "plies": len(game.moves), "updated_utc": _utc()},
              replace=True)


def _identity(referee, checkpoint_sha256=CHECKPOINT):
    if referee.analysis is None:
        OneVisitScorer(referee)(Game.new())
    if referee.native is None:
        _native(referee, Game.new())
    if referee.profile.sha256 != PROFILE_SHA256 or not referee.analysis.cuda_device_verified:
        raise ValueError("KataGo did not attest the pinned CUDA FP32 engine")
    processes = {"worker": os.getpid(), "cuda_engine": referee.analysis.process.pid,
                 "native": referee.native.process.pid}
    identity = {"device": referee.settings["cuda_device_name"], "checkpoint_sha256": checkpoint_sha256,
                "referee_sha256": PROFILE_SHA256, "pids": processes,
                "affinities": {name: [list(mask) for mask in affinities(pid)]
                               for name, pid in processes.items()}}
    _check_identity(identity, checkpoint_sha256)
    return identity


def _check_identity(identity, checkpoint_sha256=CHECKPOINT):
    roles = {"worker", "cuda_engine", "native"}
    if (identity["device"] != DEVICE or identity["checkpoint_sha256"] != checkpoint_sha256
            or identity["referee_sha256"] != PROFILE_SHA256 or identity["pids"].keys() != roles
            or identity["affinities"].keys() != roles or len(set(identity["pids"].values())) != len(roles)
            or any(masks != [sorted(AFFINITY)] for masks in identity["affinities"].values())):
        raise ValueError("Incorrect GPU model, referee, or CPU affinity")


@dataclass(frozen=True)
class GameFactory:
    run_path: str
    freeze_sha256: str

    def __call__(self, client):
        from kyu_cross_rank_schedule import load_schedule

        _, slots = load_schedule(Path(self.run_path), self.freeze_sha256)
        catalog = {s["id"]: s for s in slots}
        policies = {rank: RankedPolicy(client, rank) for rank in {r for s in slots for r in s["ranks"].values()}}
        referee = gpu_referee()
        try:
            _identity(referee)
            next(iter(policies.values()))(Game.new())
            return GameWorker(self.run_path, self.freeze_sha256, catalog, policies, referee)
        except BaseException:
            referee.close()
            raise


class GameWorker:
    schema = "cross_rank"

    @staticmethod
    def options_for_game():
        return read_json(CONFIG, CONFIG_PIN)["arms"]

    def identity(self, slot):
        return _identity(self.referee)

    @staticmethod
    def check_identity(slot, identity):
        _check_identity(identity)

    def __init__(self, run_path, freeze_pin, slots, policies, referee):
        self.run_path = Path(run_path)
        self.freeze_pin = freeze_pin
        self.slots = slots
        self.policies = policies
        self.referee = referee
        self.scorer = OneVisitScorer(referee)
        self.options = self.options_for_game()
        (self.run_path / "games").mkdir(exist_ok=True)

    def close(self):
        self.referee.close()

    def choose(self, slot, game, rngs):
        return self.choose_arm(slot, game, rngs, slot["arms"][game.position.to_play])

    def choose_arm(self, slot, game, rngs, arm):
        color = game.position.to_play
        rank = slot["ranks"][color]
        policy = self.policies[rank]
        row = {"ply": len(game.moves), "snapshot": game.snapshot, "color": color, "rank": rank, "arm": arm}
        start = monotonic()
        if arm == "raw":
            weights = policy(game)
            action, encoded = _sample_policy(weights, rngs[color])
            row.update(probabilities_f64le=encoded, network_calls=1)
        else:
            options = self.options[arm]
            budget = SearchBudget(**{k: v for k, v in options.items() if k != "margin_points"})
            if budget.simulations:
                command = {"id": f"{slot['id']}-{len(game.moves)}", "action": "clear_cache"}
                limits = dict(self.referee.settings["limits"], wall_seconds=15, cpu_seconds=8)
                echo = self.referee._call("analysis", command, _Budget(limits, self.referee._cpu), {"calls": []}, 0)
                if echo != command:
                    raise RuntimeError("KataGo did not confirm the search cache reset")
            score_best, trace = search_move(game, policy, self.scorer, budget, decision_rng(slot["seeds"][color], game))
            action = choose_for_margin(trace, options["margin_points"])
            row.update(search=dict(trace, score_best_action=score_best, margin_points=options["margin_points"]),
                       network_calls=trace["policy_calls"])
        row.update(action=action, wall_s=monotonic() - start)
        return row

    @staticmethod
    def verify_choice(slot, game, row, rng, settings):
        if row["arm"] == "raw":
            _verify_sample(game, row, rng, check_legal=False)
        else:
            _verify_search(game, row, settings[row["arm"]])

    def judged(self, operation, game, *, empirical):
        wall_start, cpu_start = monotonic(), self.referee._cpu()
        value = operation(game)
        wall = monotonic() - wall_start
        cpu = self.referee._cpu() - cpu_start
        wall_limit = LIMITS.empirical_wall_seconds if empirical else LIMITS.exact_wall_seconds
        cpu_limit = LIMITS.empirical_cpu_seconds if empirical else LIMITS.exact_cpu_seconds
        if wall > wall_limit or cpu > cpu_limit:
            raise TimeoutError(f"{operation.__name__} exceeded its judgment budget")
        return value, {"wall_s": wall, "cpu_s": cpu}

    def audit_pass(self, game):
        exact, cost = self.judged(judge_pass, game, empirical=False)
        item = {"ply": len(game.moves), "color": game.position.to_play, "exact": asdict(exact),
                "exact_cost": cost, "empirical": None}
        if exact.verdict == "unjudgeable":
            decision, cost = self.judged(self.referee.judge_pass, game, empirical=True)
            item.update(empirical=asdict(decision), empirical_cost=cost)
        return item

    def run(self, slot):
        directory = _folder(self.run_path, slot)
        if self.slots.get(slot["id"]) != slot:
            raise ValueError("Dispatched game differs from the frozen slot")
        directory.mkdir()
        started, cpu, timestamp = monotonic(), self.referee._cpu(), _utc()
        meta = _metadata(slot, self.freeze_pin)
        writer = {"pid": os.getpid(), "invocation_id": os.environ.get("INVOCATION_ID")}
        attempt_sha = save_json(directory / "attempt.json", dict(meta, slot=slot, started_utc=timestamp, **writer))
        game = Game.new(candidate_color=slot["stronger_color"])
        rngs = {color: random.Random(seed) for color, seed in slot["seeds"].items()}
        decisions, passes, ending, artifacts = [], [], {}, {}
        identity, failure = None, None
        verified = False
        stage = "setup"
        try:
            identity = self.identity(slot)
            with (directory / "moves.jsonl").open("xb", buffering=0) as journal:
                for action in slot["opening_actions"]:
                    color = game.position.to_play
                    game = game.play(color, action)
                    journal.write(json_bytes([color, action]))
                _progress(directory, "play", game)
                while game.status == "playing":
                    if monotonic() - started >= LIMITS.game_seconds:
                        raise TimeoutError("Game exceeded its wall-time budget")
                    stage = "decision"
                    row = self.choose(slot, game, rngs)
                    decisions.append(row)
                    if row["wall_s"] > LIMITS.response_seconds:
                        raise TimeoutError("Move exceeded its response budget")
                    color, action = row["color"], row["action"]
                    previous, game = game, game.play(color, action)
                    journal.write(json_bytes([color, action]))
                    if action == PASS:
                        stage = "pass"
                        audited = self.audit_pass(previous)
                        passes.append(audited)
                        empirical = audited["empirical"]
                        if (empirical and empirical["verdict"] == "unjudgeable"
                                and empirical["reason"] not in EXPECTED_PASS_UNCERTAINTY):
                            raise RuntimeError("Incomplete pass audit: " + empirical["reason"])
                    if len(game.moves) % 32 == 0:
                        _progress(directory, "play", game)
                os.fsync(journal.fileno())
            if game.status == "pending_adjudication":
                stage = "ending"
                _progress(directory, stage, game)
                pending = game
                (game, exact), cost = self.judged(adjudicate, pending, empirical=False)
                ending.update(exact=asdict(exact), exact_cost=cost)
                if game.status != "resolved":
                    (game, empirical), cost = self.judged(
                        lambda g: adjudicate_empirical(g, self.referee), pending, empirical=True)
                    ending.update(empirical=asdict(empirical), empirical_cost=cost)
            if monotonic() - started > LIMITS.game_seconds:
                raise TimeoutError("Game exceeded its wall-time budget")
            stage = "verification"
            _progress(directory, stage, game)
            native = _native(self.referee, game)
            artifacts["native.json"] = save_json(directory / "native.json", native)
            encoded = export_match_sgf(game, metadata=meta)
            artifacts["match.sgf"] = _write(directory / "match.sgf", encoded)
            checked = replay_match_sgf(encoded, authorized_hashes=_evidence_pins(ending),
                                       empirical_referee=self.referee, expected_metadata=meta)
            if (checked != game or native["actions"] != len(game.moves) or native["snapshot"] != game.snapshot
                    or len(passes) != sum(m.action == PASS for m in game.moves)):
                raise ValueError("Original moves, passes, native prefix or SGF replay disagree")
            if game.status == "unresolved":
                stage = "ending"
                _verify_unresolved(game, self.referee)
            verified = True
        except Exception as error:
            failure = {"stage": stage, "type": type(error).__name__, "detail": str(error)[:1600]}
            if "match.sgf" not in artifacts and not (directory / "match.sgf").exists():
                archived = game.fail("cross_rank_worker_fault") if game.status in ("playing", "pending_adjudication") else game
                artifacts["match.sgf"] = _write(directory / "match.sgf", export_match_sgf(archived, metadata=meta))

        reason = (failure["detail"] if failure else
                  game.outcome.reason if game.outcome else game.pending_cap or game.status)
        result = _score(game, slot["stronger_color"]) if verified else "U"
        moves = _moves(game)
        record = {"schema": f"{self.schema}_game_v1", **meta, "slot": slot, "moves": moves, "decisions": decisions,
                  "passes": passes, "ending": ending, "snapshot": game.snapshot, "failure": failure}
        artifacts["game.json.gz"] = _write(directory / "game.json.gz", gzip.compress(json_bytes(record), compresslevel=1, mtime=0))
        if (directory / "moves.jsonl").is_file():
            artifacts["moves.jsonl"] = file_hash(directory / "moves.jsonl")
        receipt = {"schema": f"{self.schema}_game_receipt_v1", **meta, **writer, "attempt_sha256": attempt_sha,
                   "slot": slot, "result": result,
                   "verified": verified, "reason": reason, "status": "fault" if failure else game.status,
                   "failure": failure, "plies": len(moves), "pass_count": sum(action == PASS for _, action in moves),
                   "pass_audits": len(passes), "started_utc": timestamp, "finished_utc": _utc(),
                   "wall_s": monotonic() - started, "cpu_s": self.referee._cpu() - cpu,
                   "identity": identity, "artifacts": artifacts}
        pin = save_json(directory / "receipt.json", receipt)
        return {"id": slot["id"], "receipt_sha256": pin}


def _check_cost(cost, empirical):
    cpu = LIMITS.empirical_cpu_seconds if empirical else LIMITS.exact_cpu_seconds
    wall = LIMITS.empirical_wall_seconds if empirical else LIMITS.exact_wall_seconds
    if not (0 <= cost["cpu_s"] <= cpu and 0 <= cost["wall_s"] <= wall):
        raise ValueError("Pass or ending exceeded its worker budget")


def _check_pass(game, passed, referee):
    snapshot = game.snapshot
    exact = passed["exact"]
    if (passed["ply"] != len(game.moves) or passed["color"] != game.position.to_play
            or exact["snapshot"] != snapshot):
        raise ValueError("Pass evidence differs from its scheduled position")
    _check_cost(passed["exact_cost"], False)
    check = judge_pass(game)
    if exact["reason"] != "proof_budget_exhausted" and any(
            exact[key] != getattr(check, key) for key in ("verdict", "reason", "witness", "alternative_gain_upper_halfpoints")):
        raise ValueError("Exact pass judgment differs from replay")
    empirical = passed["empirical"]
    if exact["verdict"] != "unjudgeable":
        if empirical is not None or exact["verdict"] not in ("premature", "acceptable"):
            raise ValueError("Unexpected pass verdict or empirical fallback")
        return
    _check_cost(passed["empirical_cost"], True)
    evidence = json.loads(empirical["evidence"])
    if (empirical["snapshot"] != snapshot or evidence["snapshot"] != snapshot
            or evidence["profile_sha256"] != PROFILE_SHA256 or evidence["status"] != empirical["verdict"]
            or evidence["method"] != "katago_pass_referee_v1" or evidence["reason"] != empirical["reason"]
            or digest(evidence.get("original")) != digest(game.action_record())):
        raise ValueError("Empirical pass evidence differs from the original game")
    if empirical["reason"] in ("pending_administrative_cap", "no_legal_nonpass_comparison"):
        if empirical["verdict"] != "unjudgeable":
            raise ValueError("An unavailable pass comparison cannot have a measured verdict")
        return
    runs = evidence["runs"]
    if [r["visits"] for r in runs] != referee.settings["pass_visits"]:
        raise ValueError("Wrong empirical pass budgets")
    sign = 1 if game.position.to_play == "W" else -1
    gains = [(r["alternative_white_score_lead"] - r["pass_white_score_lead"]) * sign for r in runs]
    if (gains != list(empirical["gains_points"]) or gains != [r["mover_gain_points"] for r in runs]
            or not all(math.isfinite(gain) for gain in gains)):
        raise ValueError("Empirical pass cost or perspective changed")
    for r in runs:
        if r["alternative"] == PASS:
            raise ValueError("Empirical pass comparison omitted the alternative")
        game.play(game.position.to_play, r["alternative"])
    verdict = ("acceptable" if all(g <= referee.settings["acceptable_gain"] for g in gains) else
               "premature" if all(g >= referee.settings["premature_gain"] for g in gains) else "unjudgeable")
    if empirical["verdict"] != verdict:
        raise ValueError("Empirical pass verdict differs from the saved comparisons")


def _sample_policy(weights, rng):
    action = rng.choices(range(PASS + 1), weights=weights, k=1)[0]
    encoded = base64.b64encode(np.asarray(weights, dtype="<f8").tobytes()).decode("ascii")
    return action, encoded


def _legal_sample_point(position, action):
    if action == PASS:
        return True
    if position.board[action] != "." or position.ko == action:
        return False
    # An adjacent empty intersection guarantees a liberty. The kernel decides surrounded plays and captures.
    if any(position.board[other] == "." for other in neighbors(action)):
        return True
    try:
        position.place(action)
    except IllegalMove:
        return False
    return True


def _verify_sample(game, row, rng, *, check_legal):
    encoded = base64.b64decode(row["probabilities_f64le"], validate=True)
    weights = np.frombuffer(encoded, dtype="<f8")
    values = weights.tolist()
    if (weights.shape != (PASS + 1,) or not np.isfinite(weights).all() or np.any(weights < 0)
            or not math.isclose(math.fsum(weights), 1, rel_tol=0, abs_tol=1e-6)
            or check_legal and any(p and not _legal_sample_point(game.position, a) for a, p in enumerate(values))
            or rng.choices(range(PASS + 1), weights=values, k=1)[0] != row["action"]
            or row["network_calls"] != 1):
        raise ValueError("Raw choice differs from the frozen player's policy or RNG")
    return values


def _verify_search(game, row, options):
    profile = {"policy": POLICY, "margin_points": options["margin_points"],
               "search": {k: v for k, v in options.items() if k != "margin_points"}}
    verify_decision(game, row, profile)


def _verify_actions(game, slot, record, referee, worker_type=GameWorker):
    settings = worker_type.options_for_game()
    openings, decisions, passes = slot["opening_actions"], record["decisions"], record["passes"]
    actual = record["moves"]
    if len(actual) < len(openings) or len(decisions) + len(openings) != len(actual):
        raise ValueError("Incomplete self-play decisions or dealt opening")
    observed_passes = 0
    rngs = {side: random.Random(seed) for side, seed in slot["seeds"].items()}
    for ply, (side, action) in enumerate(actual):
        if ply < len(openings):
            if action == PASS or action != openings[ply]:
                raise ValueError("The original game departed from its scheduled opening")
        else:
            row = decisions[ply - len(openings)]
            rank, arm = slot["ranks"][side], slot["arms"][side]
            if ((ply, side, action, rank, arm, game.snapshot) != tuple(row[key] for key in
                    ("ply", "color", "action", "rank", "arm", "snapshot"))
                    or not 0 <= row["wall_s"] <= LIMITS.response_seconds):
                raise ValueError("Decision identity differs from its game, rank or rule")
            worker_type.verify_choice(slot, game, row, rngs[side], settings)
            if action == PASS:
                if observed_passes >= len(passes):
                    raise ValueError("Missing pre-pass judgment")
                _check_pass(game, passes[observed_passes], referee)
                observed_passes += 1
        game = game.play(side, action)
    if observed_passes != len(passes):
        raise ValueError("Extra pass judgments")
    return game


def _verify_ending(original, judged, ending):
    if original.status != "pending_adjudication":
        if original != judged or original.status != "truncated" or ending:
            raise ValueError("Expected the mirrored administrative truncation")
        return
    exact = ending["exact"]
    _check_cost(ending["exact_cost"], False)
    checked, verdict = adjudicate(original)
    if (exact["snapshot"] != original.snapshot or exact["method"] != verdict.method or
            exact["reason"] != "proof_budget_exhausted" and (exact["white_minus_black_halfpoints"], exact["reason"],
                exact["payload"]) != (verdict.white_minus_black_halfpoints, verdict.reason, verdict.payload)):
        raise ValueError("Exact ending differs from the original two-pass position")
    empirical = ending.get("empirical")
    if exact["white_minus_black_halfpoints"] is not None:
        if empirical is not None or judged.outcome.kind != "score" or judged.outcome.winner != checked.outcome.winner:
            raise ValueError("Wrong exact score or unexpected empirical fallback")
        return
    _check_cost(ending["empirical_cost"], True)
    if (not empirical or empirical["status"] != judged.status or empirical["snapshot"] != original.snapshot
            or empirical["evidence"] != judged.outcome.evidence or empirical["reason"] != judged.outcome.reason
            or empirical["white_minus_black_halfpoints"] != judged.outcome.white_minus_black_halfpoints):
        raise ValueError("Ending differs from the recorded empirical judgment")
    payload = json.loads(empirical["evidence"])
    if (payload["profile_sha256"] != PROFILE_SHA256 or payload["snapshot"] != original.snapshot
            or payload["status"] != judged.status or payload["reason"] != judged.outcome.reason):
        raise ValueError("Wrong empirical referee or frozen ending")


def verify_game(run_path, slot, freeze_sha256, receipt_sha256=None, *, referee=None, worker_type=GameWorker):
    """Recheck a frozen slot using source hashes, seeded decisions, exact rules and native replay.

    The caller supplies the slot from load_schedule and its independently held freeze
    digest. An optional pinned referee can be reused for the entire offline pass. Its
    proof verifier only invokes the native board reference, never a neural prediction.
    """
    directory = _folder(run_path, slot)
    meta = _metadata(slot, freeze_sha256)
    path = directory / "receipt.json"
    receipt = read_json(path, receipt_sha256 or file_hash(path))
    if (receipt["schema"] != f"{worker_type.schema}_game_receipt_v1" or receipt["slot"] != slot
            or any(receipt[k] != v for k, v in meta.items()) or type(receipt["verified"]) is not bool):
        raise ValueError("Receipt identity differs from the frozen slot")
    attempt = read_json(directory/"attempt.json", receipt["attempt_sha256"])
    writer_keys = (*meta, "slot", "started_utc", "pid", "invocation_id")
    if (any(attempt[key] != receipt[key] for key in writer_keys)
            or receipt["identity"] is not None and receipt["identity"]["pids"]["worker"] != attempt["pid"]):
        raise ValueError("Original attempt differs from its completed receipt")
    refs = receipt["artifacts"]
    if not set(refs) <= set(FILES) or "game.json.gz" not in refs:
        raise ValueError("Unexpected game artifact paths")
    for name, pin in refs.items():
        if file_hash(directory/name) != pin:
            raise ValueError(f"Original {name} differs from its receipt")
    with gzip.open(directory/"game.json.gz", "rb") as stream:
        record = json.load(stream)
    if (record["schema"] != f"{worker_type.schema}_game_v1" or record["slot"] != slot
            or any(record[k] != v for k, v in meta.items()) or record["failure"] != receipt["failure"]):
        raise ValueError("Recorded game differs from its receipt")
    actual = record["moves"]
    if "moves.jsonl" in refs:
        with (directory/"moves.jsonl").open("rb") as journal:
            if [json.loads(line) for line in journal] != actual:
                raise ValueError("Original move journal differs from the game")
    if (receipt["plies"] != len(actual) or receipt["pass_count"] != sum(a == PASS for _, a in actual)
            or receipt["pass_audits"] != len(record["passes"])):
        raise ValueError("Move or pass counts differ from the game")
    if not receipt["verified"]:
        if receipt["result"] != "U" or not receipt["failure"] or receipt["status"] != "fault":
            raise ValueError("Fault must remain unresolved")
        return receipt
    if receipt["failure"] is not None or refs.keys() != set(FILES):
        raise ValueError("Verified game has missing original evidence or a fault")
    worker_type.check_identity(slot, receipt["identity"])
    with gpu_referee() if referee is None else nullcontext(referee) as checker:
        if checker.profile.sha256 != PROFILE_SHA256:
            raise ValueError("Unexpected offline referee")
        original = _verify_actions(Game.new(candidate_color=slot["stronger_color"]), slot, record, checker, worker_type)
        native = read_json(directory/"native.json", refs["native.json"])
        if (native != _native(checker, original) or original.snapshot != native["snapshot"]
                or len(actual) != native["actions"] or record["snapshot"] != original.snapshot):
            raise ValueError("Native history receipt does not reproduce")
        judged = replay_match_sgf((directory/"match.sgf").read_bytes(), empirical_referee=checker,
                                  authorized_hashes=_evidence_pins(record["ending"]), expected_metadata=meta)
        if judged.status == "unresolved":
            _verify_unresolved(judged, checker)
    if (_moves(judged) != actual or judged.snapshot != original.snapshot or judged.status != receipt["status"]
            or _score(judged, slot["stronger_color"]) != receipt["result"]
            or (judged.outcome.reason if judged.outcome else judged.pending_cap) != receipt["reason"]):
        raise ValueError("Exported ending or score from the stronger side differs from the receipt")
    _verify_ending(original, judged, record["ending"])
    return receipt
