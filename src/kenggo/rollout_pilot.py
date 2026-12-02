"""Freeze and run a paired, CPU-only search-budget pilot from the repository root."""

import argparse
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys

from kenggo.baseline_matches import _generated_records, _source_identity, authorize_evidence
from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import read, reference
from kenggo.go import Game
from kenggo.human_rank_matches import _components, _cpu
from kenggo.katago_referee import _Budget
from kenggo.learned_agent import POLICY as RAW_POLICY, learned_agent_profile
from kenggo.matches import AgentProfile, ExperimentBudget, MatchLimits, make_schedule, read_records, run_schedule
from kenggo.pilot_jobs import JobLimits, run_job
from kenggo.resource_ledger import BudgetLedger
from kenggo.rollout_imitation import prepare_positions, run_imitation
from kenggo.rollout_panel import verify_trace
from kenggo.rollout_search import POLICY, SearchBudget, SearchMatchFactory, search_profile


BUDGET_ID = "e4-rollout-search-20261202"
ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(Path(path).read_text())


def _ledger(root):
    return BudgetLedger.open(root / "resources.json", budget_id=BUDGET_ID, gpu_seconds=0)


def _charge(ledger, name, cpu_seconds, explanation):
    ledger.reserve(name, estimate_gpu_seconds=0, shutdown_gpu_seconds=0, metadata={"purpose": explanation})
    ledger.record(name, allocations=[], outcome="completed", cpu_seconds=cpu_seconds,
                  wall_seconds=0, arm_shares={"shared": 1})


def _source():
    source = _source_identity()
    if source["patch_sha256"] != sha256(b"").hexdigest():
        raise ValueError("Freeze and execute production from a clean commit")
    return source


def _setup(config, source):
    base = read(config["base_request"])
    budgets = {("greedy" if n == 0 else f"mcts{n}"): SearchBudget(n, config["width"], config["depth"],
               config["exploration_points"]) for n in (0, *config["simulation_budgets"])}
    if (config["schema"] != "rollout_pilot_v1" or base["schema"] != "fixed_human_12k_matches_v1"
            or base["rank"] != "12k" or len(budgets) != 1 + len(config["simulation_budgets"])):
        raise ValueError("Expected distinct budgets and the frozen fixed-opponent 12k request")
    request = dict(base, source_revision=source["commit"], seed=config["match_seed"],
                   pairs=config["color_pairs"], bootstrap_seed=config["bootstrap_seed"])
    raw_schedule, factories, referee, _ = _components(request)
    artifacts = factories[RAW_POLICY].artifacts

    def raw(arm):
        return learned_agent_profile(arm, artifacts, "12k", source_revision=source["commit"], panel="candidate")

    arms = [raw("raw")] + [search_profile(raw(arm), b, referee.profile_sha256) for arm, b in budgets.items()]
    factories[POLICY] = SearchMatchFactory(artifacts, source["commit"], referee)
    provenance = {**raw_schedule["provenance"], "pilot_config_sha256": json_hash(config),
                  "base_request": config["base_request"], "base_request_rebound": request}
    schedule = make_schedule(arms=arms, profiles=[AgentProfile.from_dict(raw_schedule["profiles"][0])],
        pairs=config["color_pairs"], seed=config["match_seed"], scope="rollout_pilot", control_arm="raw",
        limits=MatchLimits(**request["match_limits"]), referee_profile=raw_schedule["referee_profile"],
        provenance=provenance)
    return schedule, factories, referee, budgets


def prepare(config_path, config_pin, root, start):
    config = read_json(config_path, config_pin)
    source = _source()
    if start.tzinfo is None or start > datetime.now(timezone.utc):
        raise ValueError("The allowance needs a timezone-aware start at or before preparation")
    deadline = start + timedelta(seconds=config["wall_seconds"])
    block, imitation = (JobLimits(**config[k]) for k in ("block_limits", "imitation_limits"))
    pairs = config["color_pairs"]
    if (config["coordination_cpu_seconds"] + pairs * (block.cpu_seconds + 150) + imitation.cpu_seconds + 150
            >= config["cpu_seconds"] or pairs * block.output_bytes + imitation.output_bytes >= config["output_bytes"]
            or datetime.now(timezone.utc) + timedelta(seconds=max(block.wall_seconds, imitation.wall_seconds) + 120)
            >= deadline):
        raise ValueError("The frozen jobs and shutdown reserves must fit the separate pilot allowance")
    schedule, _, _, _ = _setup(config, source)
    positions = prepare_positions(config["development_inputs"], config["positions_per_game"])
    old = read(config["previous_diagnostics"])
    if (old["inputs"]["frozen"]["sha256"] != config["development_inputs"]["sha256"]
            or old["inputs"]["checkpoint"]["sha256"] != schedule["arm_profiles"][0]["checkpoint_sha256"]):
        raise ValueError("Match and imitation inputs must bind the same historical checkpoint")
    root.mkdir(parents=True, exist_ok=False)
    ledger = BudgetLedger.create(root / "resources.json", budget_id=BUDGET_ID, gpu_seconds=0)
    _charge(ledger, "coordination", config["coordination_cpu_seconds"],
            "Fixed conservative charge for design, implementation, fixtures, routine verification, review and delivery")
    save_json(root / "schedule.json", schedule)
    save_json(root / "positions.json", positions)
    frozen = {"schema": "rollout_pilot_freeze_v1", "source": source, "config": reference(config_path),
              "schedule": reference(root / "schedule.json"), "positions": reference(root / "positions.json"),
              "blocks": sorted({s["block_id"] for s in schedule["slots"]}),
              "start_utc": start.isoformat(), "deadline_utc": deadline.isoformat(),
              "no_training": True, "gpu_seconds": 0}
    return save_json(root / "freeze.json", frozen)


def block_schedule(schedule, block):
    slots = [s for s in schedule["slots"] if s["block_id"] == block]
    if not slots:
        raise ValueError("Unknown frozen block")
    return {**schedule, "slots": slots}


def _native_prefix(referee, record):
    moves = record["state"]["moves"]
    game = Game.new(candidate_color=record["slot"]["candidate_color"])
    for color, action in moves:
        game = game.play(color, action)
    evidence = {"calls": []}
    referee._native_state(game, moves, _Budget(referee.settings["limits"], referee._cpu), evidence, original=True)
    return {"snapshot": game.snapshot, "actions": len(moves), "native_call": evidence["calls"][0]}


def play_block(schedule, factories, referee_factory, config, output, deadline):
    output.mkdir(parents=True, exist_ok=False)
    envelope = config["block_limits"]
    remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
    budget = ExperimentBudget(.8 * envelope["cpu_seconds"], min(remaining, envelope["wall_seconds"]) - 480,
                              int(.7 * envelope["output_bytes"]))
    ready = _cpu()
    errors = []
    try:
        generated = run_schedule(schedule, output / "matches", budget=budget,
            agent_factories=factories, referee_factory=referee_factory)
    except Exception as error:
        errors.append({"stage": "play", "error": repr(error)})
        generated = _generated_records(output / "matches", schedule)
    after = _cpu()
    auth_pin, authorized = authorize_evidence(output, schedule, generated,
        config_pin=json_hash(config), provenance_pin=json_hash(schedule["provenance"]))
    verified = {}
    with referee_factory() as referee:
        for slot_id in generated:
            try:
                saved, records = read_records(output / "matches", slot_ids=[slot_id],
                    authorized_hashes=authorized, empirical_referee=referee)
                if saved != schedule or records[slot_id] != generated[slot_id]:
                    raise ValueError("Replayed record differs from the generated record")
                verified[slot_id] = _native_prefix(referee, records[slot_id])
            except Exception as error:
                errors.append({"stage": "replay", "slot": slot_id, "error": repr(error)})
    runner_file = output / "matches/run.json"
    runner_cpu = _read(runner_file)["cpu_seconds"] if runner_file.exists() else sum(
        row["cost"]["cpu_seconds"] for row in generated.values())
    worker_cpu = _cpu() + max(0.0, runner_cpu - (after - ready))
    source = _source()
    if source != schedule["provenance"]["source"]:
        raise ValueError("Source changed before the native receipts were sealed")
    result = {"source": source, "schedule_sha256": json_hash(schedule), "authorization_sha256": auth_pin, "verified": verified,
              "errors": errors, "scheduled": len(schedule["slots"]), "recorded": len(generated),
              "conservative_worker_cpu_seconds": worker_cpu}
    save_json(output / "verification.json", result)
    return len(verified) == len(schedule["slots"]) and not errors


def preflight(schedule, factories, output):
    game = Game.new(candidate_color="W").play("B", 60)
    previous, checks = [], []
    for profile in schedule["arm_profiles"] + schedule["profiles"]:
        with closing(factories[profile["policy"]](profile, 79567)) as agent:
            decision = agent.choose(game)
        game.play("W", decision.action)
        if decision.search is not None:
            verify_trace(game, {"action": decision.action, "network_calls": decision.network_calls,
                                "search": decision.search}, profile)
            lines = decision.search["trajectories"]
            if lines[:len(previous)] != previous:
                raise ValueError("At a common root, the smaller budget must be a prefix of the larger budget")
            previous = lines
        checks.append({"arm": profile["id"], "action": decision.action, "policy_calls": decision.network_calls,
                       "score_queries": decision.search["score_queries"] if decision.search is not None else None})
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "checks.json", checks)


def _worker(root, freeze_pin, name):
    frozen = read_json(root / "freeze.json", freeze_pin)
    if name not in {"preflight", "imitation", *frozen["blocks"]}:
        raise ValueError("Unscheduled worker")
    job = _read(root / name / "job.json")
    if (job["status"] != "running" or job["pid"] != os.getpid() or job["run_id"] != name
            or name not in _ledger(root).snapshot()["state"]["reservations"]
            or _read(root / "production-launch.json")["freeze_sha256"] != freeze_pin):
        raise ValueError("The one-use launch must own the worker and its resource reservation")
    config = read(frozen["config"])
    if frozen["source"] != _source():
        raise ValueError("Production source differs from the frozen source")
    schedule, factories, referee, budgets = _setup(config, frozen["source"])
    if schedule != read(frozen["schedule"]):
        raise ValueError("Regenerated executable schedule differs from its freeze")
    output = root / name / "worker"
    if name == "preflight":
        preflight(schedule, factories, output)
        success = True
    elif name == "imitation":
        run_imitation(config["development_inputs"], read(frozen["positions"]), factories[RAW_POLICY].artifacts,
                      referee, budgets, config["imitation_seed"], output,
                      limit_per_game=config["positions_per_game"], bootstrap_seed=config["bootstrap_seed"])
        success = True
    elif name in frozen["blocks"]:
        success = play_block(block_schedule(schedule, name), factories, referee, config, output,
                             datetime.fromisoformat(frozen["deadline_utc"]))
    if frozen["source"] != _source():
        raise ValueError("Production source changed while the worker ran")
    return success


def measured(root, name, limits, command):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", UV_CACHE_DIR=str(ROOT / ".cache/uv"),
               UV_PYTHON_INSTALL_DIR=str(ROOT / ".cache/python"))
    return run_job(command, root / name, cwd=ROOT, limits=limits, ledger=_ledger(root),
                   run_id=name, arm_shares={name: 1}, environment=env)


def _supervise(root, freeze_pin, name):
    frozen = read_json(root / "freeze.json", freeze_pin)
    config = read(frozen["config"])
    limits = (JobLimits(240, 300, 16 * 1024**2) if name == "preflight" else
              JobLimits(**config["imitation_limits" if name == "imitation" else "block_limits"]))
    if datetime.now(timezone.utc) + timedelta(seconds=limits.wall_seconds + limits.shutdown_seconds) >= datetime.fromisoformat(frozen["deadline_utc"]):
        raise ValueError("Insufficient time for the reserved worker")
    job = measured(root, name, limits, [sys.executable, "-m", "kenggo.rollout_pilot", "worker",
                                       str(root), freeze_pin, name])
    if name in frozen["blocks"]:
        verification = root / name / "worker/verification.json"
        runner = root / name / "worker/matches/run.json"
        conservative = (_read(verification)["conservative_worker_cpu_seconds"] if verification.exists()
                        else _read(runner)["cpu_seconds"] if runner.exists() else 0)
        supplement = max(0, conservative - job["child_cpu_seconds"])
        if supplement:
            _charge(_ledger(root), name + "-supplement", supplement, "Inner match/replay conservative CPU excess")
    return name, job["status"]


def run(root, pin):
    frozen = read_json(root / "freeze.json", pin)
    if frozen["source"] != _source():
        raise ValueError("Search pilot must execute at its frozen source")
    names = ["imitation", *frozen["blocks"]]
    save_json(root / "production-launch.json", {"freeze_sha256": pin, "workers": names})
    if _supervise(root, pin, "preflight")[1] != "completed":
        save_json(root / "production-stop.json", {"workers": {"preflight": "failed"}})
        return False
    with ProcessPoolExecutor(max_workers=len(names), mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(_supervise, root, pin, name) for name in names]
        results = [job.result() for job in jobs]
    save_json(root / "production-stop.json", {"workers": dict(results)})
    return all(status == "completed" for _, status in results)


def auxiliary(root, pin, name, limits, command):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", name):
        raise ValueError("A measurement needs a local job identifier")
    with (root / "auxiliary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _auxiliary(root, pin, name, limits, command)


def _auxiliary(root, pin, name, limits, command):
    frozen = read_json(root / "freeze.json", pin)
    config = read(frozen["config"])
    state = _ledger(root).snapshot()["state"]
    if (not (root / "production-stop.json").is_file() or state["reservations"] or state["budget_breached"]
            or sum(e["cpu_seconds"] for e in state["entries"]) + limits.cpu_seconds + 150 > config["cpu_seconds"]
            or sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) + limits.output_bytes > config["output_bytes"]
            or datetime.now(timezone.utc) + timedelta(seconds=limits.wall_seconds + limits.shutdown_seconds)
                >= datetime.fromisoformat(frozen["deadline_utc"])):
        raise ValueError("Auxiliary check does not fit the remaining settled allowance")
    return measured(root, name, limits, command)["status"] == "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    init = modes.add_parser("prepare")
    init.add_argument("config", type=Path)
    init.add_argument("pin")
    init.add_argument("output", type=Path)
    init.add_argument("--start-utc", required=True, type=datetime.fromisoformat)
    for name in ("run", "worker", "measure"):
        cmd = modes.add_parser(name)
        cmd.add_argument("output", type=Path)
        cmd.add_argument("pin")
        if name != "run":
            cmd.add_argument("name")
        if name == "measure":
            cmd.add_argument("wall", type=int)
            cmd.add_argument("cpu", type=int)
            cmd.add_argument("bytes", type=int)
            cmd.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mode == "prepare":
        print(prepare(args.config, args.pin, root, args.start_utc))
        return
    if args.mode == "run":
        success = run(root, args.pin)
    elif args.mode == "worker":
        success = _worker(root, args.pin, args.name)
    else:
        success = auxiliary(root, args.pin, args.name, JobLimits(args.wall, args.cpu, args.bytes), args.command)
    raise SystemExit(0 if success else 1)


if __name__ == "__main__":
    main()
