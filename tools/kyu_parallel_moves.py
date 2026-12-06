"""Time matched archived decisions with CPU game workers sharing one CUDA policy."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
from pathlib import Path
import random

import torch

from kenggo.calibration_matches import choose_for_margin
from kenggo.checkpoints import file_hash, read_json, save_json
from kenggo.go import Game, PASS, opponent
from kenggo.katago_referee import _Budget
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng, search_move
from kyu_gpu_engine import PROFILE_SHA256, gpu_referee
from kyu_gpu_move_probe import CHECKPOINT, CONFIG, CONFIG_PIN, RANKS, load_gpu_policy
from kyu_gpu_route_probe import ARCHIVE_SHA256, sample as archived_routes


ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = Path("runs/e4-cross-rank-preflight-2026-12-05")
PROTOCOL = Path("runs/e4-four-core-preflight-2026-12-06/protocol-v1.json")
PROTOCOL_PIN = "64ce674fec756c4acf68566c9bbf8c7a85635ee2257b53ca4ea3ffe49d299096"
ORDER = (("serial1x1", "four1", "four4"), ("four1", "four4", "serial1x1"),
         ("four4", "serial1x1", "four1"), ("four4", "four1", "serial1x1"),
         ("serial1x1", "four4", "four1"))
WINDOW = 24
LEAF_TOLERANCE = 0.02


def source_game(reference, record, *, expected_slot_pin=None):
    record_path = ROOT / reference["path"]
    slot_path = record_path.parents[1] / "slots" / (record["slot"]["id"] + ".json")
    slot_pin = expected_slot_pin or file_hash(slot_path)
    receipt = read_json(slot_path, slot_pin)
    moves = record["state"]["moves"]
    if (receipt["record"] != reference or receipt["slot"] != record["slot"] or not receipt["verified"]
            or receipt["fault"] or not receipt["native"] or receipt["native"]["snapshot"] != record["snapshot"]
            or receipt["native"]["actions"] != len(moves) or record["actual_actions"] != len(moves)
            or file_hash(record_path.with_suffix(".sgf")) != record["sgf_sha256"]
            or record["candidate_profile"]["checkpoint_sha256"] != CHECKPOINT):
        raise ValueError("Archived decision source differs from its native receipt, SGF or checkpoint")
    slot = record["slot"]
    return {"record": reference, "slot_sha256": slot_pin, "sgf_sha256": record["sgf_sha256"],
            "slot_id": slot["id"], "rank": record["candidate_profile"]["conditioning_rank"],
            "candidate_color": slot["candidate_color"], "candidate_seed": slot["candidate_seed"],
            "other_seed": slot["opponent_seed"], "moves": moves, "final_snapshot": record["snapshot"]}


def raw_sample():
    games, cases, jobs = {}, {}, []
    for row, record in archived_routes():
        pin = row["record"]["sha256"]
        source = games[pin] = source_game(row["record"], record)
        n = len(source["moves"])
        starts = [0, (n - WINDOW) // 2, n - WINDOW]
        if min(b - a for a, b in zip(starts, starts[1:])) < WINDOW:
            raise ValueError("Archived game is too short for disjoint windows")
        snapshots = {d["move_index"]: d["snapshot"] for d in record["decisions"] if d["move_index"] < n}
        snapshots[n] = source["final_snapshot"]
        for phase, start in zip(("early", "middle", "late"), starts, strict=True):
            case = f"{row['rank']}-{phase}"
            stop = start + WINDOW
            cases[case] = {"source": pin, "start": start, "stop": stop, "rank": row["rank"],
                           "phase": phase, "snapshot": snapshots[start], "end_snapshot": snapshots[stop]}
            jobs.append({"id": case, "case": case})
    return {"original_screen_summary_sha256": ARCHIVE_SHA256, "games": games, "cases": cases, "jobs": jobs}


def search_sample(protocol, release):
    refs = {x["path"]: x for x in release["evidence_files"]}
    files = [refs[str(PREVIOUS / name)] for name in
             ("moves/sample.json", "moves/full-v1/round-1.json", "cost-inputs/history-v1.json")]
    sample, gpu, history = [read_json(ROOT / r["path"], r["sha256"]) for r in files]
    if gpu["phase"] != "full" or gpu["round"] != 1 or gpu["sample_sha256"] != files[0]["sha256"]:
        raise ValueError("Expected the pinned, full, singleton GPU reference")
    reference_rows = {r["snapshot"]: r for r in gpu["rows"]}
    arms = defaultdict(lambda: defaultdict(list))
    for row in sample["rows"]:
        arms[row["arm"]][row["rank"]].append(row)
    exposure = Counter()
    for edge in release["proposal"]["panels"]["rank_and_search"]["matchups"]:
        for side in ("stronger", "weaker"):
            exposure[history["selected_rules"][edge[side]]] += edge["games"]
    mix = protocol["search_slots"]
    if (sum(mix.values()) != 54 or dict(exposure) != {arm: count*32 for arm, count in mix.items()}
            or len(reference_rows) != 99):
        raise ValueError("Proposed selected-rule exposures or archived singleton coverage changed")
    games, cases, jobs = {}, {}, []
    first_use = {}
    for offset, (arm, count) in enumerate(sorted(mix.items())):
        for i in range(count):
            rank = RANKS[(i + offset) % len(RANKS)]
            group = sorted(arms[arm][rank], key=lambda r: r["move_index"])
            if len(group) != 3:
                raise ValueError("Three frozen phases per rank and arm are required")
            phase = (i // 3 + i % 3 + offset) % 3
            row = group[phase]
            pin = row["record"]["sha256"]
            if pin not in games:
                record = read_json(ROOT / row["record"]["path"], pin)
                games[pin] = source_game(row["record"], record, expected_slot_pin=row["slot_sha256"])
            ref = reference_rows[row["snapshot"]]
            src = games[pin]
            if ((ref["rank"], ref["arm"], ref["ply"]) != (rank, arm, row["move_index"])
                    or (src["rank"], src["candidate_color"], src["candidate_seed"]) != (rank, row["color"], row["seed"])
                    or src["moves"][ref["ply"]] != [row["color"], ref["cpu_action"]]):
                raise ValueError("GPU record differs from its frozen source decision")
            case = row["snapshot"]
            cases[case] = {"source": pin, "start": ref["ply"], "snapshot": case, "rank": rank, "arm": arm,
                           "phase": ("early", "middle", "late")[phase], "reference_action": ref["gpu_action"],
                           "reference_trace": ref["gpu_search"]}
            job = f"{arm}-{i+1:02d}"
            jobs.append({"id": job, "case": case, "repeat_of": first_use.get(case)})
            first_use.setdefault(case, job)
    return {"sources": files, "rule_counts": mix, "schedule_rule_exposures": dict(exposure),
            "games": games, "cases": cases, "jobs": jobs}


def prepare(phase, repeats):
    protocol = read_json(ROOT / PROTOCOL, PROTOCOL_PIN)
    ref = protocol["previous_release"]
    release = read_json(ROOT / ref["path"], ref["sha256"])
    if (release["trained_checkpoint_sha256"] != CHECKPOINT or release["gpu_profile_sha256"] != PROFILE_SHA256
            or protocol["raw_move_windows"] != {"games": 6, "consecutive_plies": WINDOW, "phases_per_game": 3}
            or protocol["move_modes"] != {"serial1x1": [1, 1], "four1": [4, 1], "four4": [4, 4]}):
        raise ValueError("Expected the four-core preflight and frozen checkpoint")
    work = raw_sample() if phase == "raw" else search_sample(protocol, release)
    rounds = []
    for i in range(repeats):
        order = [j["id"] for j in work["jobs"]]
        random.Random(2026120607 + i).shuffle(order)
        rounds.append({"repeat": i+1, "modes": list(ORDER[i]), "job_order": order})
    return {**work, "schema": "kyu_four_core_move_sample_v1", "phase": phase,
            "protocol_sha256": PROTOCOL_PIN, "previous_release": ref, "checkpoint_sha256": CHECKPOINT,
            "scorer_profile_sha256": PROFILE_SHA256, "config_sha256": CONFIG_PIN, "leaf_tolerance": LEAF_TOLERANCE,
            "modes": protocol["move_modes"], "affinity": protocol["cpu_affinity"], "gpu": protocol["gpu"],
            "rounds": rounds}


def starting_states(sample):
    by_source = defaultdict(lambda: defaultdict(list))
    for key, case in sample["cases"].items():
        by_source[case["source"]][case["start"]].append(key)
    states = {}
    for pin, starts in by_source.items():
        src = sample["games"][pin]
        color = src["candidate_color"]
        rngs = {color: random.Random(src["candidate_seed"]), opponent(color): random.Random(src["other_seed"])}
        game = Game.new(candidate_color=color)
        last = max(starts)
        for ply in range(last + 1):
            for key in starts.get(ply, ()):
                if game.snapshot != sample["cases"][key]["snapshot"]:
                    raise ValueError(f"Complete rules history differs for archived case {key}")
                states[key] = (game, {c: rng.getstate() for c, rng in rngs.items()})
            if ply < last:
                mover, action = src["moves"][ply]
                rngs[mover].random()
                game = game.play(mover, action)
    return states


@dataclass(frozen=True)
class MoveFactory:
    sample_path: str
    pin: str

    def __call__(self, client):
        return MoveWorker(client, read_json(self.sample_path, self.pin))


class MoveWorker:
    def __init__(self, client, sample):
        self.sample = sample
        self.states = starting_states(sample)
        self.policies = {case["rank"]: RankedPolicy(client, case["rank"]) for case in sample["cases"].values()}
        self.policies[next(iter(self.policies))](Game.new())
        self.referee = None
        if sample["phase"] == "search":
            self.settings = read_json(CONFIG, CONFIG_PIN)["arms"]
            self.queries = []
            self.referee = gpu_referee(trace_sink=self.record_query)
            try:
                self.score = OneVisitScorer(self.referee)
                self.score(Game.new())
            except BaseException:
                self.close()
                raise

    def record_query(self, kind, request, reply):
        self.queries.append({"kind": kind, "request": sha256(request).hexdigest(),
                             "response": sha256(reply).hexdigest()})

    def run(self, job):
        case = self.sample["cases"][job["case"]]
        game, states = self.states[job["case"]]
        src = self.sample["games"][case["source"]]
        policy = self.policies[case["rank"]]
        if self.sample["phase"] == "raw":
            rngs = {}
            for color, state in states.items():
                rngs[color] = random.Random(0)
                rngs[color].setstate(state)
            actions = []
            for color, actual in src["moves"][case["start"]:case["stop"]]:
                action = rngs[color].choices(range(PASS+1), weights=policy(game), k=1)[0]
                # The proposed action gets a rules check even when the saved trajectory took another move.
                proposal = game.play(color, action)
                game = proposal if actual == action else game.play(color, actual)
                actions.append(action)
            return {"id": job["id"], "case": job["case"], "actions": actions, "end_snapshot": game.snapshot}

        options = self.settings[case["arm"]]
        budget = SearchBudget(**{k: v for k, v in options.items() if k != "margin_points"})
        self.queries.clear()
        if budget.simulations:
            command = {"id": job["id"], "action": "clear_cache"}
            limits = dict(self.referee.settings["limits"], wall_seconds=15, cpu_seconds=8)
            echoed = self.referee._call("analysis", command, _Budget(limits, self.referee._cpu), {"calls": []}, 0)
            if echoed != command:
                raise RuntimeError("KataGo did not confirm its between-decision cache reset")
        _, trace = search_move(game, policy, self.score, budget, decision_rng(src["candidate_seed"], game))
        action = choose_for_margin(trace, options["margin_points"])
        game.play(game.position.to_play, action)
        if not self.referee.analysis.cuda_device_verified:
            raise RuntimeError("CUDA leaf scorer device or precision unverified")
        return {"id": job["id"], "case": job["case"], "action": action, "trace": trace,
                "scorer_requests": list(self.queries), "cache_clears": int(bool(budget.simulations))}

    def close(self):
        if self.referee is not None:
            self.referee.close()


def check_search(expected, row):
    reference, trace = expected["reference_trace"], row["trace"]
    problems = []
    if row["action"] != expected["reference_action"]:
        problems.append("chosen_action")
    fields = ("simulations", "depth", "policy_calls", "score_queries", "exact_leaves", "prepass_estimates", "truncated_estimates")
    if any(trace[k] != reference[k] for k in fields):
        problems.append("search_counts")
    if [(x["action"], x["visits"]) for x in trace["candidates"]] != [(x["action"], x["visits"]) for x in reference["candidates"]]:
        problems.append("candidates_or_visits")
    left, right = trace["trajectories"], reference["trajectories"]
    if [[x[k] for k in ("actions", "kind", "tree_plies")] for x in left] != [
            [x[k] for k in ("actions", "kind", "tree_plies")] for x in right]:
        problems.append("simulation_paths")
    max_delta = max((abs(x["white_score"] - y["white_score"]) for x, y in zip(left, right)), default=0.)
    if not math.isfinite(max_delta) or max_delta > LEAF_TOLERANCE:
        problems.append("leaf_score")
    if len(row["scorer_requests"]) != trace["score_queries"] + row["cache_clears"]:
        problems.append("scorer_requests")
    return problems, max_delta


def check_result(sample, output, tasks, baseline):
    rows = output["rows"]
    if len(rows) != len(tasks) or any((r["id"], r["case"]) != (t["id"], t["case"])
                                      for r, t in zip(rows, tasks, strict=True)):
        raise ValueError("One returned result is required for every frozen task")
    matches = known = decisions = calls = queries = 0
    errors = []
    max_delta = 0.
    for row in rows:
        case = sample["cases"][row["case"]]
        if sample["phase"] == "raw":
            source = sample["games"][case["source"]]
            moves = source["moves"][case["start"]:case["stop"]]
            chosen = row["actions"]
            same = sum(a == actual for a, (color, actual) in zip(chosen, moves, strict=True)
                       if color == source["candidate_color"])
            expected = sum(color == source["candidate_color"] for color, _ in moves)
            if same != expected:
                errors.append([row["id"], "archived_candidate_action"])
            if row["end_snapshot"] != case["end_snapshot"]:
                errors.append([row["id"], "end_snapshot"])
            if baseline is not None and baseline[row["id"]] != chosen:
                errors.append([row["id"], "serial_gpu_action"])
            known += expected
            matches += same
            decisions += len(chosen)
            calls += len(chosen)
        else:
            problems, delta = check_search(case, row)
            errors.extend([row["id"], p] for p in problems)
            max_delta = max(max_delta, delta)
            decisions += 1
            known += 1
            matches += int(row["action"] == case["reference_action"])
            calls += row["trace"]["policy_calls"]
            queries += row["trace"]["score_queries"]
    requests = sum(int(size)*count for size, count in output["batch_histogram"].items())
    if requests != calls:
        errors.append(["pool", "policy_forward_row_count"])
    if not all(affinity == sample["affinity"] for affinity in output["worker_affinities"]):
        errors.append(["pool", "worker_affinity"])
    return {"decisions": decisions, "reference_choices": known, "same_choices": matches,
            "policy_calls": calls, "score_queries": queries, "max_abs_leaf_score_delta": max_delta,
            "mismatches": errors, "ok": not errors}


def benchmark(phase, output, repeats):
    from kyu_gpu_batch import run_pool

    output.mkdir(parents=True, exist_ok=False)
    sample = prepare(phase, repeats)
    pin = save_json(output / "sample.json", sample)
    if sorted(os.sched_getaffinity(0)) != sample["affinity"]:
        raise RuntimeError("The benchmark requires the four pinned physical cores")
    jobs = {job["id"]: job for job in sample["jobs"]}
    client = load_gpu_policy()
    device = torch.cuda.get_device_name(client.device)
    if device != sample["gpu"]:
        raise RuntimeError("Unexpected policy GPU")
    for width in range(1, 5):
        client.probabilities([Game.new()]*width, ["12k"]*width)
    factory = MoveFactory(str((output / "sample.json").resolve()), pin)
    summary = []
    baseline = None
    for plan in sample["rounds"]:
        tasks = [jobs[key] for key in plan["job_order"]]
        for mode in plan["modes"]:
            workers, max_batch = sample["modes"][mode]
            repeat = plan["repeat"]
            dest = output / f"round-{repeat}-{mode}.json"
            started = datetime.now(timezone.utc).isoformat()
            receipt = {"phase": phase, "repeat": repeat, "mode": mode, "sample_sha256": pin,
                       "workers": workers, "max_batch": max_batch, "started": started, "gpu": device}
            try:
                result = run_pool(client, factory, tasks, workers=workers, max_batch=max_batch, timeout_s=240)
                checks = check_result(sample, result, tasks, baseline)
                if baseline is None and phase == "raw":
                    if mode != "serial1x1":
                        raise ValueError("Raw cross-mode checks require the first serial GPU decisions")
                    baseline = {r["id"]: r["actions"] for r in result["rows"]}
                receipt.update(result, **checks)
            except BaseException as error:
                receipt.update(ok=False, error=repr(error), finished=datetime.now(timezone.utc).isoformat())
                save_json(dest, receipt)
                raise
            receipt["finished"] = datetime.now(timezone.utc).isoformat()
            record_pin = save_json(dest, receipt)
            summary.append({k: receipt[k] for k in ("repeat", "mode", "wall_s", "decisions", "same_choices", "ok")}
                           | {"file": dest.name, "sha256": record_pin})
            print(repeat, mode, f"{receipt['wall_s']:.3f}s", "ok" if receipt["ok"] else checks["mismatches"], flush=True)
    ok = all(r["ok"] for r in summary)
    save_json(output / "result.json", {"phase": phase, "ok": ok, "sample_sha256": pin, "rounds": summary})
    if not ok:
        raise RuntimeError("At least one completed mode differed from the frozen integrity checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("raw", "search"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    benchmark(args.phase, args.output, args.repeats)


if __name__ == "__main__":
    main()
