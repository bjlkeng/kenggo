"""Bounded, exploratory history-16 games against same-rank KataGo Human SL."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

from kenggo.baseline_matches import (RefereeFactory, _generated_records, _source_identity,
                                     authorize_evidence)
from kenggo.checkpoints import file_hash, json_hash, read_json, save_json
from kenggo.go import canonical, digest
from kenggo.katago_human import (HumanMatchFactory, HumanProfile, POLICY as HUMAN_POLICY,
                                 ReferenceBudget, human_agent_profile)
from kenggo.katago_referee import Profile
from kenggo.learned_agent import (LearnedArtifacts, LearnedMatchFactory, POLICY as LEARNED_POLICY,
                                  learned_agent_profile)
from kenggo.learner import ModelConfig
from kenggo.matches import ExperimentBudget, MatchLimits, make_schedule, read_records, run_schedule
from kenggo.match_statistics import summarize


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "human_rank_matches_v1"
FIXED_12K_SCHEMA = "fixed_human_12k_matches_v1"
FINALIZATION_SECONDS = 120
SCOPE = ("Single-checkpoint exploratory raw play against fixed KataGo Human SL profiles. "
         "Engine-relative evidence only; no human-rank or qualification claim. The learned "
         "model receives its own rank, unknown opponent rank and missing clocks. Human SL "
         "embeds its pinned KGS/date/clock/same-rank-opponent context.")
TARGET_RANK_SCOPE = SCOPE.replace(
    "its own rank, unknown opponent rank and missing clocks.",
    "only its target rank and missing clocks; it has no opponent-rank input.")


def _reference(value):
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError("Every reference needs a path and independent SHA-256")
    return read_json(ROOT / value["path"], value["sha256"])


def _paths(profile, values):
    if not isinstance(values, dict) or set(values) != set(profile.data["artifacts"]) | {"runtime_root"}:
        raise ValueError("Pin every engine artifact and runtime directory")
    result = {}
    for name, path in values.items():
        if not isinstance(path, str) or not path:
            raise ValueError("Engine paths must be explicit")
        path = (ROOT / path).resolve()
        if name != "runtime_root" and file_hash(path) != profile.data["artifacts"][name]:
            raise ValueError(f"Engine artifact differs from its profile: {name}")
        result[name] = str(path)
    return result


def _components(request):
    fields = {"schema", "phase", "rank", "pairs", "seed", "bootstrap_seed", "source_revision",
              "learned_artifacts", "human_profile", "referee_profile", "human_paths", "referee_paths",
              "human_budget", "match_limits", "runner_budget"}
    if (not isinstance(request, dict) or set(request) != fields or request["schema"] not in (SCHEMA, FIXED_12K_SCHEMA)
            or request["phase"] not in ("probe", "sample")
            or request["rank"] not in tuple(f"{r}k" for r in range(12, 0, -1))
            or type(request["bootstrap_seed"]) is not int or request["bootstrap_seed"] < 0):
        raise ValueError("Use an explicit exploratory same-rank kyu request")
    raw = dict(request["learned_artifacts"])
    raw["model_config"] = ModelConfig(**raw["model_config"])
    artifacts = LearnedArtifacts(**raw)
    model = artifacts.model_config
    if model.history != 16 or model.history_input != 64 or not model.rank_conditioned:
        raise ValueError("Matches require a genuine rank-conditioned history-16 checkpoint")
    config = read_json(ROOT / artifacts.config_path, artifacts.config_sha256)
    manifest = read_json(ROOT / artifacts.checkpoint_manifest, artifacts.checkpoint_sha256)
    if (ModelConfig(**config["parameters"]["model"]) != model
            or manifest["config_sha256"] != artifacts.config_sha256
            or manifest["provenance_sha256"] != artifacts.provenance_sha256
            or config["inputs"]["normalizer"]["sha256"] != artifacts.normalizer_sha256
            or config["inputs"]["examples"]["sha256"] != artifacts.examples_sha256
            or file_hash(ROOT / artifacts.normalizer_path) != artifacts.normalizer_sha256):
        raise ValueError("The checkpoint and inputs must bind the declared history model")
    artifacts = replace(artifacts, checkpoint_manifest=str((ROOT / artifacts.checkpoint_manifest).resolve()),
                        config_path=str((ROOT / artifacts.config_path).resolve()),
                        normalizer_path=str((ROOT / artifacts.normalizer_path).resolve()))
    human_ref, referee_ref = request["human_profile"], request["referee_profile"]
    _reference(human_ref)
    _reference(referee_ref)
    human = HumanProfile.load(ROOT / human_ref["path"], human_ref["sha256"])
    referee = Profile.load(ROOT / referee_ref["path"], referee_ref["sha256"])
    human_paths, referee_paths = _paths(human, request["human_paths"]), _paths(referee, request["referee_paths"])
    human_budget = ReferenceBudget(**request["human_budget"])
    limits, budget = MatchLimits(**request["match_limits"]), ExperimentBudget(**request["runner_budget"])
    if (set(request["human_budget"]) != set(asdict(human_budget))
            or set(request["match_limits"]) != set(asdict(limits))
            or set(request["runner_budget"]) != set(asdict(budget))):
        raise ValueError("Freeze all reference and execution limits explicitly")
    revision, rank = request["source_revision"], request["rank"]
    candidate = learned_agent_profile(f"history16-{rank}", artifacts, rank,
                                      source_revision=revision, panel="candidate")
    fixed_opponent = request["schema"] == FIXED_12K_SCHEMA
    opponent_rank = "12k" if fixed_opponent else rank
    opponent = human_agent_profile(f"human-sl-{opponent_rank}", human, opponent_rank,
                                   source_revision=revision, budget=human_budget)
    provenance = {"source": {"commit": revision, "patch_sha256": sha256(b"").hexdigest()},
                  "phase": request["phase"], "request_sha256": json_hash(request),
                  "inputs": {"checkpoint": {"path": artifacts.checkpoint_manifest,
                                             "sha256": artifacts.checkpoint_sha256},
                             "config": {"path": artifacts.config_path, "sha256": artifacts.config_sha256},
                             "normalizer": {"path": artifacts.normalizer_path,
                                            "sha256": artifacts.normalizer_sha256},
                             "human_profile": human_ref, "referee_profile": referee_ref}}
    schedule = make_schedule(arms=[candidate], profiles=[opponent], pairs=request["pairs"],
        seed=request["seed"], purpose="validation", scope="fixed_human_12k" if fixed_opponent else "human_rank", limits=limits,
        referee_profile={"sha256": referee.sha256, "device": "cpu"}, provenance=provenance)
    factories = {LEARNED_POLICY: LearnedMatchFactory(artifacts, revision),
                 HUMAN_POLICY: HumanMatchFactory(human, **human_paths, budget=human_budget,
                                                source_revision=revision)}
    referee_factory = RefereeFactory(str((ROOT / referee_ref["path"]).resolve()), referee.sha256,
                                     **referee_paths)
    return schedule, factories, referee_factory, budget


def prepare_schedule(request):
    """Freeze one rank's color pairs before any game outcomes are observed."""
    return _components(json.loads(canonical(request)))[0]


def _cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


def _behavior(schedule, records):
    flags = {}
    for flag in ("runtime_failure", "cap", "unresolved", "dispute", "premature_pass", "length_tail"):
        values = [records.get(slot["id"], {}).get("behavior", {}).get(flag) for slot in schedule["slots"]]
        flags[flag] = {"true": sum(v is True for v in values), "false": sum(v is False for v in values),
                       "unknown_or_missing": sum(v is None for v in values), "scheduled": len(values)}
    passes = [value for record in records.values() for value in record["candidate_passes"]]
    return {"flags": flags, "passes": {verdict: sum(p["verdict"] == verdict for p in passes)
            for verdict in ("acceptable", "premature", "unjudgeable")},
            "lengths": [{"slot_id": slot, "actions": r["actual_actions"], "censored": r["censored"]}
                        for slot, r in records.items()]}


def run_one_rank(request, schedule, output, deadline_utc):
    """Run once in an externally supervised process; never launch or mutate a ledger."""
    started, cpu_started = time.monotonic(), _cpu()
    request, schedule = json.loads(canonical(request)), json.loads(canonical(schedule))
    expected, factories, referee_factory, budget = _components(request)
    if schedule != expected:
        raise ValueError("The schedule differs from its frozen request")
    deadline = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("The worker needs an absolute timezone-aware deadline")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    request_pin = save_json(output / "request.json", request)
    schedule_pin = save_json(output / "schedule.json", schedule)
    generated, replayed, errors = {}, {}, []
    runner_cost = authorization_pin = None
    before_runner = after_runner = None
    source = schedule["provenance"]["source"]
    progress = {"schema": request["schema"], "phase": request["phase"], "rank": request["rank"],
                "status": "preparing", "scheduled_games": len(schedule["slots"]),
                "request_sha256": request_pin, "schedule_sha256": schedule_pin,
                "deadline_utc": deadline.isoformat()}

    def persist(status):
        progress.update(status=status, recorded_games=len(generated), records_replayed=len(replayed))
        save_json(output / "progress.json", progress, replace=True)

    persist("preparing")
    try:
        if _source_identity() != source:
            raise ValueError("The match worker requires its clean, committed source")
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        wall = min(budget.wall_seconds - (time.monotonic() - started), remaining) - FINALIZATION_SECONDS
        cpu = budget.cpu_seconds - (_cpu() - cpu_started) - FINALIZATION_SECONDS
        if wall <= 0 or cpu <= 0:
            raise TimeoutError("No match allowance remains after the finalization reserve")
        execution_budget = replace(budget, wall_seconds=wall, cpu_seconds=cpu)
        save_json(output / "execution_budget.json", asdict(execution_budget))
        persist("playing")
        before_runner = _cpu()
        try:
            generated = run_schedule(schedule, output / "matches", budget=execution_budget,
                                     agent_factories=factories, referee_factory=referee_factory)
        except Exception as error:
            errors.append({"stage": "playing", "type": type(error).__name__, "message": str(error)})
            generated = _generated_records(output / "matches", schedule)
        after_runner = _cpu()
        if (output / "matches/run.json").is_file():
            runner_cost = json.loads((output / "matches/run.json").read_text())
        persist("authorizing_replay")
        authorization_pin, authorized = authorize_evidence(output, schedule, generated,
            config_pin=request_pin, provenance_pin=json_hash(schedule["provenance"]))
        persist("replaying")
        referee = referee_factory() if authorized else None
        try:
            saved, replayed = read_records(output / "matches", authorized_hashes=authorized,
                                           empirical_referee=referee)
            if saved != schedule or replayed != generated:
                replayed = {}
                raise ValueError("Replayed records differ from the generated evidence")
        finally:
            if referee is not None:
                referee.close()
        if _source_identity() != source:
            replayed = {}
            raise ValueError("Source changed during the match worker")
    except Exception as error:
        errors.append({"stage": progress["status"], "type": type(error).__name__, "message": str(error)})
    scores = summarize(schedule, replayed, bootstrap_seed=request["bootstrap_seed"], resamples=10000)
    scores_pin = save_json(output / "scores.json", scores)
    arm = schedule["arms"][0]
    interval = scores["arms"][arm]["interval"]
    measured_cpu = _cpu() - cpu_started
    conservative_cpu = (before_runner - cpu_started + runner_cost["cpu_seconds"] + _cpu() - after_runner
                        if runner_cost is not None and after_runner is not None else measured_cpu)
    costs = {"cpu_seconds": max(measured_cpu, conservative_cpu),
             "measured_cpu_seconds": measured_cpu,
             "conservative_cpu_supplement": max(0, conservative_cpu - measured_cpu),
             "wall_seconds": time.monotonic() - started, "gpu_seconds": 0}
    if (costs["cpu_seconds"] > budget.cpu_seconds or costs["wall_seconds"] > budget.wall_seconds
            or datetime.now(timezone.utc) >= deadline):
        errors.append({"stage": "finalization", "type": "BudgetExceeded", "message": "Rank worker envelope exhausted"})
    status = "failed" if errors else "completed" if len(replayed) == len(schedule["slots"]) else "incomplete"
    persist(status)
    model = ModelConfig(**request["learned_artifacts"]["model_config"])
    scope = TARGET_RANK_SCOPE if model.target_rank_only else SCOPE
    if request["schema"] == FIXED_12K_SCHEMA:
        scope = ("Raw target-rank play against fixed Human SL 12k with its 12k opponent context. "
                 "Learned clocks are missing. Single-checkpoint engine-relative comparison.")
    result = {**progress, "scope": scope, "arm": arm, "errors": errors, "costs": costs,
              "source": source, "runner_cost": runner_cost, "scores_sha256": scores_pin,
              "evidence_authorization_sha256": authorization_pin, "scores": scores,
              "behavior": _behavior(schedule, replayed),
              "missing_slots": [s["id"] for s in schedule["slots"] if s["id"] not in generated],
              "unverified_slots": sorted(set(generated) - set(replayed)),
              "sgfs": [{"slot_id": slot, "path": f"matches/{r['sgf_file']}", "sha256": r["sgf_sha256"],
                        "replayed": slot in replayed} for slot, r in generated.items()],
              "descriptive_parity": {"band": [.4, .6], "interval95_inside_band": .4 <= interval[0] <= interval[1] <= .6,
                                     "interval95_contains_half": interval[0] <= .5 <= interval[1],
                                     "claim": "Conditional fixed-engine comparison only; no rank calibration."},
              "exploratory": True, "human_rank_claim": False, "qualification_claim": False}
    save_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("schedule")
    parser.add_argument("output")
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--schedule-sha256", required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    result = run_one_rank(read_json(args.request, args.request_sha256),
                          read_json(args.schedule, args.schedule_sha256), args.output, args.deadline_utc)
    print(json.dumps({key: result[key] for key in ("status", "rank", "scheduled_games", "records_replayed")}))
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
