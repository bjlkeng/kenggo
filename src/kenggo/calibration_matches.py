"""Play and verify one common-seed color pair at a fixed kyu and search setting."""

from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from kenggo.baseline_matches import _generated_records, _source_identity, authorize_evidence
from kenggo.checkpoints import file_hash, json_hash, read_json, save_json
from kenggo.continuation_data import reference
from kenggo.human_rank_matches import SCHEMA as SAME_RANK_SCHEMA, _components, _cpu
from kenggo.katago_human import ENGINE_CONTEXT
from kenggo.learned_agent import POLICY as RAW_POLICY, learned_agent_profile
from kenggo.matches import AgentProfile, ExperimentBudget, InfrastructureError, MatchLimits, make_schedule, read_records, run_schedule
from kenggo.rollout_panel import verify_trace
from kenggo.rollout_pilot import _native_prefix
from kenggo.rollout_search import POLICY as ROLLOUT_POLICY, SearchBudget, SearchMatchFactory, search_profile


POLICY = "learned_calibration_rollout_v1"
SCOPE = "kyu_calibration_pair"
EMPTY_PATCH = sha256(b"").hexdigest()
REPLAY_RESERVE_SECONDS = 120


def _margin(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("The root score margin must be a finite nonnegative number of points")
    return value


def _settings(settings):
    if not isinstance(settings, dict) or set(settings) != {
            "simulations", "width", "depth", "exploration_points", "margin_points"}:
        raise ValueError("Freeze the simulation budget, width, depth, exploration and root score margin")
    margin = _margin(settings["margin_points"])
    budget = SearchBudget(**{key: value for key, value in settings.items() if key != "margin_points"})
    if budget.simulations == 0 and margin:
        raise ValueError("A policy-only choice has no estimated score to compare with a margin")
    return budget, margin


def choose_for_margin(trace, margin):
    """Keep the highest-prior move until the best estimated lead clears the margin."""
    margin = _margin(margin)
    edges = trace["candidates"]
    top = edges[0]
    if trace["simulations"] == 0:
        return top["action"]
    best = max(edges, key=lambda edge: (edge["mean_score"], edge["prior"], -edge["action"]))
    return best["action"] if best["mean_score"] - top["mean_score"] >= margin else top["action"]


def _calibration_profile(ordinary, margin):
    data = ordinary.data
    return AgentProfile.from_dict({
        **data, "policy": POLICY, "margin_points": margin,
        "sampling": "highest_mean_with_score_margin" if margin else data["sampling"],
        "pins": {**data["pins"], "calibration_implementation": file_hash(__file__)}})


class _CalibratedAgent:
    def __init__(self, underlying, margin):
        self.underlying, self.margin = underlying, margin

    def choose(self, game):
        scored = self.underlying.choose(game)
        action = choose_for_margin(scored.search, self.margin)
        trace = dict(scored.search, score_best_action=scored.action, margin_points=self.margin)
        return replace(scored, action=action, search=trace)

    def close(self):
        self.underlying.close()


@dataclass(frozen=True)
class CalibrationFactory:
    underlying: SearchMatchFactory

    def __call__(self, profile, seed):
        raw = learned_agent_profile(profile["id"], self.underlying.artifacts, profile["conditioning_rank"],
                                    source_revision=self.underlying.source_revision, panel="candidate")
        budget, margin = _settings({**profile["search"], "margin_points": profile["margin_points"]})
        ordinary = search_profile(raw, budget, self.underlying.referee_factory.profile_sha256)
        if _calibration_profile(ordinary, margin).data != profile:
            raise InfrastructureError("Calibration player differs from its pinned checkpoint, scorer or decision rule")
        return _CalibratedAgent(self.underlying(ordinary.data, seed), margin)


def verify_decision(game, decision, profile):
    trace = decision.get("search")
    if (profile["policy"] != POLICY or not isinstance(trace, dict)
            or trace.get("margin_points") != profile["margin_points"]
            or type(trace.get("score_best_action")) is not int):
        raise ValueError("Missing or unrelated score-margin search receipt")
    verify_trace(game, dict(decision, action=trace["score_best_action"]), dict(profile, policy=ROLLOUT_POLICY))
    if choose_for_margin(trace, profile["margin_points"]) != decision["action"]:
        raise ValueError("Played action differs from the frozen score-margin decision")


def validate_pair(schedule):
    from kenggo.matches import validate_schedule

    provenance = schedule["provenance"]
    spec, raw = provenance["calibration"], provenance["raw_profile"]
    if (len(schedule["arm_profiles"]) != 1 or len(schedule["profiles"]) != 1
            or len(schedule["slots"]) != 2 or schedule["purpose"] != "validation"
            or schedule["control_arm"] is not None or schedule["seed"] != spec["seed"]):
        raise ValueError("Calibration requires one independent same-rank color pair")
    candidate, opponent = schedule["arm_profiles"][0], schedule["profiles"][0]
    # The underlying raw profile obeys the same full rank, history and Human SL contract.
    validate_schedule(dict(schedule, scope="human_rank", arm_profiles=[raw]))
    if (raw["id"] != spec["arm"] or raw["conditioning_rank"] != spec["rank"]
            or raw["model"].get("target_rank_only") is not True or raw["device"] != "cpu"
            or opponent["device"] != "cpu" or opponent["family"] != "katago_human"
            or opponent["engine_context"] != ENGINE_CONTEXT or opponent["conditioning_rank"] != spec["rank"]
            or provenance["source"] != {"commit": raw["source_revision"], "patch_sha256": EMPTY_PATCH}
            or opponent["source_revision"] != raw["source_revision"]
            or raw["checkpoint_sha256"] != provenance["inputs"]["checkpoint"]["sha256"]
            or schedule["referee_profile"] != {"sha256": provenance["inputs"]["referee_profile"]["sha256"], "device": "cpu"}
            or opponent["pins"]["reference_profile"] != provenance["inputs"]["human_profile"]["sha256"]):
        raise ValueError("The calibration pair must bind the same kyu, checkpoint, engine context, source and scorer")
    if spec["settings"] is None:
        if candidate != raw:
            raise ValueError("Raw control profile differs from its frozen policy")
        return
    budget, margin = _settings(spec["settings"])
    ordinary = search_profile(AgentProfile.from_dict(raw), budget, schedule["referee_profile"]["sha256"])
    expected = _calibration_profile(ordinary, margin).data
    for name in ("search_implementation", "calibration_implementation"):
        expected["pins"][name] = provenance["search_pins"][name]
    if candidate != expected:
        raise ValueError("Calibration candidate differs from its declared settings or pins")


def setup(base_request, rank, arm_id, settings, seed, source):
    if source.get("patch_sha256") != EMPTY_PATCH:
        raise ValueError("Calibration requires an immutable clean production revision")
    request = dict(base_request, schema=SAME_RANK_SCHEMA, rank=rank, pairs=1, phase="sample",
                   seed=seed, source_revision=source["commit"])
    baseline, factories, referee, _ = _components(request)
    raw = AgentProfile.from_dict(dict(baseline["arm_profiles"][0], id=arm_id))
    candidate = raw
    provenance = {**baseline["provenance"], "raw_profile": raw.data,
                  "calibration": {"rank": rank, "arm": arm_id, "settings": settings, "seed": seed},
                  "base_request_sha256": json_hash(base_request)}
    if settings is not None:
        budget, margin = _settings(settings)
        candidate = _calibration_profile(search_profile(raw, budget, referee.profile_sha256), margin)
        provenance["search_pins"] = {name: candidate.data["pins"][name]
                                     for name in ("search_implementation", "calibration_implementation")}
        factories[POLICY] = CalibrationFactory(SearchMatchFactory(factories[RAW_POLICY].artifacts, source["commit"], referee))
    schedule = make_schedule(arms=[candidate], profiles=[AgentProfile.from_dict(baseline["profiles"][0])],
                             pairs=1, seed=seed, scope=SCOPE, limits=MatchLimits(**request["match_limits"]),
                             referee_profile=baseline["referee_profile"], provenance=provenance)
    if seed % 2:
        schedule["slots"].reverse()
    return schedule, factories, referee


def _game(slot, record, receipt, directory):
    rec_path, sgf_path = (directory / (slot["id"] + suffix) for suffix in (".json", ".sgf"))
    row = {"slot": slot, "color": slot["candidate_color"], "verified": receipt is not None,
           "result": "U", "reason": "missing_or_unverified", "native_result": None, "fault": None,
           "original_reason": None, "actual_actions": None, "native": receipt,
           "record": reference(rec_path) if rec_path.is_file() else None,
           "sgf": reference(sgf_path) if sgf_path.is_file() else None,
           "candidate_moves": 0, "decision_wall_seconds": 0.0, "decision_cpu_seconds": 0.0,
           "policy_calls": 0, "score_queries": 0, "changed_top": None}
    if record is not None:
        row["native_result"], row["original_reason"] = record["result"], record["reason"]
    if receipt is None:
        return row
    faulty = record["fault"] is not None or record["behavior"]["runtime_failure"] is True
    decisions = [d for d in record["decisions"] if d["color"] == slot["candidate_color"]
                 and d["move_index"] < record["actual_actions"] and type(d["action"]) is int]
    searches = [d for d in decisions if "search" in d]
    row.update(result="U" if faulty else record["result"], reason=record["reason"], fault=faulty,
               actual_actions=record["actual_actions"], candidate_moves=len(decisions),
               decision_wall_seconds=math.fsum(d["cost"]["wall_seconds"] for d in decisions),
               decision_cpu_seconds=math.fsum(d["cost"]["cpu_seconds"] for d in decisions),
               policy_calls=sum(d["network_calls"] for d in decisions),
               score_queries=sum(d["search"]["score_queries"] for d in searches),
               changed_top=(sum(d["action"] != d["search"]["candidates"][0]["action"] for d in searches)
                            if record["candidate_profile"]["policy"] == POLICY else None),
               capped=record["behavior"]["cap"], ending_kind=record["outcome_kind"])
    return row


def _replay(sid, record, schedule, directory, authorized, engine):
    saved, replayed = read_records(directory, slot_ids=[sid], authorized_hashes=authorized, empirical_referee=engine)
    if saved != schedule or record != replayed[sid]:
        raise ValueError("Original game differs from its frozen schedule or replay")
    native = _native_prefix(engine, record)
    if native["snapshot"] != record["snapshot"] or native["actions"] != record["actual_actions"]:
        raise ValueError("Native replay differs from the recorded board or move count")
    return native


def play_pair(base_request, rank, arm_id, settings, seed, source, output, deadline):
    started, initial_cpu = time.monotonic(), _cpu()
    if not isinstance(deadline, datetime) or deadline.utcoffset() is None or _source_identity() != source:
        raise ValueError("Match execution needs its frozen source and timezone-aware deadline")
    schedule, factories, referee = setup(base_request, rank, arm_id, settings, seed, source)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = root / "matches"
    if any(p.exists() for p in (directory, root / "slots", root / "evidence_authorization.json",
                                root / "partial-result.json", root / "result.json")):
        raise FileExistsError("This color pair already has match evidence")
    schedule_pin = save_json(root / "schedule.json", schedule)
    schedule_ref = {"path": str(root / "schedule.json"), "sha256": schedule_pin}
    records, verified_rows, errors = {}, {}, []
    authorization = None
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds() - REPLAY_RESERVE_SECONDS
    limits = base_request["runner_budget"]
    play_start = _cpu()
    if remaining > 2 * schedule["limits"]["response_seconds"] + schedule["limits"]["shutdown_seconds"]:
        budget = ExperimentBudget(limits["cpu_seconds"], min(remaining, limits["wall_seconds"]), limits["output_bytes"])
        try:
            records = run_schedule(schedule, directory, budget=budget, agent_factories=factories, referee_factory=referee)
        except Exception as error:
            errors.append({"stage": "play", "error": repr(error)})
            try:
                records = _generated_records(directory, schedule)
            except (OSError, ValueError) as recovery_error:
                errors.append({"stage": "read_generated", "error": repr(recovery_error)})
    else:
        errors.append({"stage": "play", "error": "Insufficient time for a game decision and verification"})
    play_cpu = _cpu() - play_start
    runner_file = directory / "run.json"
    runner_cpu = (json.loads(runner_file.read_text())["cpu_seconds"] if runner_file.is_file()
                  else sum(r["cost"]["cpu_seconds"] for r in records.values()))
    identity = {"rank": rank, "arm": arm_id, "settings": settings, "seed": seed, "source": source, "schedule": schedule_ref}

    def summary():
        games = [verified_rows.get(slot["id"]) or _game(slot, records.get(slot["id"]), None, directory)
                 for slot in sorted(schedule["slots"], key=lambda s: s["candidate_color"])]
        return {"schema": "calibration_pair_v1", **identity, "authorization": authorization, "games": games,
                "errors": errors, "wall_seconds": time.monotonic() - started, "gpu_seconds": 0,
                "cpu_seconds": _cpu() - initial_cpu + max(0.0, runner_cpu - play_cpu)}

    if records:
        try:
            auth_pin, authorized = authorize_evidence(root, schedule, records,
                config_pin=json_hash(schedule["provenance"]["calibration"]), provenance_pin=json_hash(schedule["provenance"]))
            authorization = {"path": str(root / "evidence_authorization.json"), "sha256": auth_pin}
            file_pins = read_json(authorization["path"], auth_pin)["records"]
            (root / "slots").mkdir()
            with closing(referee()) as engine:
                for sid, record in records.items():
                    try:
                        native = _replay(sid, record, schedule, directory, authorized, engine)
                    except Exception as error:
                        errors.append({"stage": "replay", "slot": sid, "error": repr(error)})
                        continue
                    if _source_identity() != source:
                        raise ValueError("Production source changed during replay")
                    row = _game(record["slot"], record, native, directory)
                    pins = file_pins[sid]
                    if (row["record"] is None or row["sgf"] is None
                            or row["record"]["sha256"] != pins["record_sha256"]
                            or row["sgf"]["sha256"] != pins["sgf_sha256"]):
                        raise ValueError("Native-replayed files no longer match the original authorization")
                    save_json(root / "slots" / (sid + ".json"), {"schema": "calibration_slot_v1",
                              **identity, "authorization": authorization, **row})
                    verified_rows[sid] = row
                    save_json(root / "partial-result.json", summary(), replace=True)
        except Exception as error:
            errors.append({"stage": "verification", "error": repr(error)})
    if _source_identity() != source:
        raise ValueError("Production source changed during the pair")
    result = summary()
    save_json(root / "result.json", result)
    return result
