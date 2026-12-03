"""Freeze, supervise and reconcile the same-rank policy-search calibration."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sys
import time

from kenggo.baseline_matches import _source_identity
from kenggo.calibration_imitation import prepare_sample, run_rank
from kenggo.calibration_matches import play_pair, setup, verify_decision
from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import read, reference
from kenggo.go import Game
from kenggo.pilot_jobs import JobLimits, run_job
from kenggo.resource_ledger import BudgetLedger


ROOT = Path(__file__).resolve().parents[2]
UNIT = "kenggo-e4-kyu-calibration-20261203.service"
EMPTY_HASH = sha256(b"").hexdigest()


def now():
    return datetime.now(timezone.utc)


def load(path):
    return json.loads(Path(path).read_text())


def store(path, value):
    return save_json(path, value, replace=False)


def phase_end(config, phase):
    hours = config["screen_hours"] if phase in ("screen", "human") else config["match_hours"]
    return datetime.fromisoformat(config["start_utc"]) + timedelta(hours=hours)


def check_host(config):
    cpus = set(config["preflight_cpus"])
    if set(os.sched_getaffinity(0)) != cpus:
        raise ValueError("The controller and workers must be bound to the approved half-machine CPU set")
    cores = set()
    available = set()
    for cpu_path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        number = int(cpu_path.name[3:])
        topology = cpu_path / "topology"
        physical = (int((topology / "physical_package_id").read_text()), int((topology / "core_id").read_text()))
        available.add(physical)
        if number in cpus:
            cores.add(physical)
    if 2 * len(cores) != len(available) or len(cpus) != config["concurrency"]:
        raise ValueError("CPU topology differs from the frozen three-core design")


def cgroup_usage():
    encoded = Path("/proc/self/cgroup").read_text().split("0::", 1)[1].strip()
    cpu_stat = Path("/sys/fs/cgroup") / encoded.lstrip("/") / "cpu.stat"
    counters = {key: int(value) for key, value in (line.split() for line in cpu_stat.read_text().splitlines())}
    return {"path": encoded, "cpu_usage_usec": counters["usage_usec"], "utc": now().isoformat()}


def pair_seed(pool_seed, phase, rank, wave):
    return int.from_bytes(sha256(f"kyu-calibration-v1/{pool_seed}/{phase}/{rank}/{wave}".encode()).digest()[:8], "big")


def player_seeds(seed):
    rng = random.Random(seed)
    a = rng.randrange(2**63)
    b = rng.randrange(2**63)
    while a == b:
        b = rng.randrange(2**63)
    return [a, b]


def profile_signature(schedule):
    fields = ("rules", "komi_halfpoints", "scope", "purpose", "arm_profiles", "profiles", "referee_profile",
              "context", "limits")
    return json_hash({key: schedule[key] for key in fields})


def prepare(config_path, config_pin, root):
    config = read_json(config_path, config_pin)
    check_host(config)
    start = datetime.fromisoformat(config["start_utc"])
    if not start <= now() < phase_end(config, "screen"):
        raise ValueError("The frozen first-stage window is not open")
    if (config["schema"] != "e4_kyu_calibration_v1" or len(set(config["arm_order"])) != len(config["arms"])
            or set(config["arm_order"]) != config["arms"].keys() or config["ranks"] != [f"{n}k" for n in range(12, 0, -1)]):
        raise ValueError("Invalid frozen grid")
    source = _source_identity()
    if source["patch_sha256"] != EMPTY_HASH:
        raise ValueError("A clean source revision is required")
    base = read(config["base_request"])
    read(config["historical_pilot"])
    sample = prepare_sample(config["development"])
    profile_pins = {}
    seeds, used = {}, set()
    for phase in ("screen", "confirmation"):
        seeds[phase] = []
        for wave in range(1, config[f"{phase}_rounds"] + 1):
            row = {}
            for rank in config["ranks"]:
                seed = pair_seed(config["seed"], phase, rank, wave)
                players = player_seeds(seed)
                if {seed, *players} & used or len({seed, *players}) != 3:
                    raise ValueError("Seed collision across independent pairs")
                used.update((seed, *players))
                row[rank] = {"seed": seed, "player_seeds": players}
            seeds[phase].append(row)
    preflight = []
    game = Game.new(candidate_color="W").play("B", 60)
    for rank in config["ranks"]:
        profile_pins[rank] = {}
        for arm in config["arm_order"]:
            controls = config["arms"][arm]
            seed = seeds["screen"][0][rank]["seed"]
            schedule, factories, _ = setup(base, rank, arm, controls, seed, source)
            signature = profile_signature(schedule)
            profile_pins[rank][arm] = signature
            if rank in ("12k", "1k"):
                profiles = schedule["arm_profiles"] + (schedule["profiles"] if arm == "raw" else [])
                for profile in profiles:
                    with closing(factories[profile["policy"]](profile, seed)) as agent:
                        decision = agent.choose(game)
                    game.play("W", decision.action)
                    if decision.search is not None:
                        verify_decision(game, {"action": decision.action, "network_calls": decision.network_calls,
                                               "search": decision.search}, profile)
                    preflight.append({"rank": rank, "id": profile["id"], "action": decision.action,
                                      "policy": profile["policy"], "calls": decision.network_calls})
    root.mkdir(parents=True, exist_ok=False)
    for name, value in (("profiles", profile_pins), ("seeds", seeds), ("sample", sample), ("preflight", preflight)):
        store(root / (name + ".json"), value)
    data = {"schema": "kyu_calibration_freeze_v1", "source": source,
            "config": {"path": str(Path(config_path).resolve().relative_to(ROOT)), "sha256": config_pin},
            "start_utc": start.isoformat(), "deadline_utc": (start + timedelta(hours=config["wall_hours"])).isoformat(),
            **{name: reference(root / (name + ".json")) for name in ("profiles", "seeds", "sample", "preflight")}}
    return store(root / "freeze.json", data)


def make_plan(config, seeds, phase, wave, chosen=None):
    if phase == "human":
        specs = [{"name": rank, "kind": "human", "rank": rank, "seed": config["imitation_seed"]} for rank in config["ranks"]]
    else:
        specs = []
        for rank in config["ranks"]:
            arms = config["arm_order"] if phase == "screen" else [chosen[rank]]
            for arm in arms:
                specs.append({"name": rank + "--" + arm, "kind": "pair", "rank": rank, "arm": arm,
                              **seeds[phase][wave-1][rank]})
    order = random.Random(pair_seed(config["seed"], phase, "job-order", wave))
    order.shuffle(specs)
    return {"phase": phase, "wave": wave, "jobs": specs}


def batch_folder(root, phase, wave):
    return root / phase / f"wave-{wave:03d}"


def cell_worker(root, freeze_pin, phase, wave, plan_pin, name, end):
    frozen = read_json(root / "freeze.json", freeze_pin)
    config = read(frozen["config"])
    check_host(config)
    if now() >= end or end > phase_end(config, phase) or frozen["source"] != _source_identity():
        raise ValueError("Worker missed its frozen window or source binding")
    folder = batch_folder(root, phase, wave)
    plan = read_json(folder / "plan.json", plan_pin)
    spec, = (job for job in plan["jobs"] if job["name"] == name)
    job = load(folder / "jobs" / name / "job.json")
    if job["status"] != "running" or job["pid"] != os.getpid() or job["run_id"] != name:
        raise ValueError("The active bounded job must own its worker")
    output = folder / "jobs" / name / "worker"
    base = read(config["base_request"])
    if phase == "human":
        run_rank(base, config["development"], read(frozen["sample"]), spec["rank"], config["arms"], spec["seed"], output)
    else:
        value = play_pair(base, spec["rank"], spec["arm"], config["arms"][spec["arm"]], spec["seed"],
                          frozen["source"], output, end)
        schedule = read(value["schedule"])
        verify_schedule(schedule, spec, read(frozen["profiles"])[spec["rank"]][spec["arm"]])
    if _source_identity() != frozen["source"]:
        raise ValueError("Worker source changed during execution")


def verify_schedule(schedule, spec, pin):
    if (profile_signature(schedule) != pin or schedule["seed"] != spec["seed"]
            or schedule["arms"] != [spec["arm"]] or len(schedule["slots"]) != 2
            or {s["candidate_color"] for s in schedule["slots"]} != {"B", "W"}
            or any([s["candidate_seed"], s["opponent_seed"]] != spec["player_seeds"] for s in schedule["slots"])):
        raise ValueError("Executable schedule differs from the frozen profiles or player seeds")


def supervise(args):
    root, freeze_pin, plan_pin, phase, wave, name, ledger_path, ledger_id, end_text, time_limit = args
    folder = batch_folder(root, phase, wave)
    dest = folder / "jobs" / name
    if dest.exists():
        return name
    end = datetime.fromisoformat(end_text)
    seconds = min(time_limit, (end - now()).total_seconds() - 18)
    if seconds < 10:
        return name
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    local_end = min(end, now() + timedelta(seconds=seconds - 2))
    argv = [sys.executable, "-m", "kenggo.calibration_study", "worker", str(root), freeze_pin, phase,
            str(wave), plan_pin, name, local_end.isoformat()]
    ledger = BudgetLedger.open(ledger_path, budget_id=ledger_id, gpu_seconds=0)
    run_job(argv, dest, cwd=ROOT, limits=JobLimits(seconds, seconds * 6, 256 * 1024**2),
            ledger=ledger, run_id=name, arm_shares={name: 1}, environment=env)
    return name


def budget_allows_wave(durations, remaining, multiplier, reserve):
    return remaining > reserve + (multiplier * max(durations[-3:]) if durations else 0)


def wave_receipt(folder, spec):
    job_dir = folder / "jobs" / spec["name"]
    job = job_dir / "job.json"
    result = job_dir / "worker/result.json"
    partial = job_dir / "worker/partial-result.json"
    return {"name": spec["name"], "status": load(job)["status"] if job.exists() else "not_started",
            "job": reference(job) if job.exists() else None, "result": reference(result) if result.exists() else None,
            "partial": reference(partial) if partial.exists() else None,
            "slots": [reference(f) for f in sorted((job_dir / "worker/slots").glob("s*.json"))]}


def execute_wave(root, freeze_pin, config, plan, invocation):
    phase, wave = plan["phase"], plan["wave"]
    folder = batch_folder(root, phase, wave)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        done = load(folder / "done.json")
        if read(done["plan"]) != plan:
            raise ValueError("Saved wave changed")
        return done
    plan_path = folder / "plan.json"
    if plan_path.exists() and load(plan_path) != plan:
        raise ValueError("A started wave must keep its original schedule")
    if not plan_path.exists():
        store(plan_path, plan)
    plan_ref = reference(plan_path)
    opened_path = folder / "opened.json"
    if not opened_path.exists():
        store(opened_path, {"utc": now().isoformat(), "plan_sha256": plan_ref["sha256"]})
    ledger_id = f"kyu-{phase}-{wave}-{invocation}"
    ledger_file = folder / f"resources-{invocation}.json"
    BudgetLedger.create(ledger_file, budget_id=ledger_id, gpu_seconds=0)
    (folder / "jobs").mkdir(exist_ok=True)
    end = phase_end(config, phase)
    opened = datetime.fromisoformat(load(opened_path)["utc"])
    before = cgroup_usage()
    existing = sum((folder / "jobs" / s["name"]).exists() for s in plan["jobs"])
    def progress(n):
        save_json(root / "progress.json", {"phase": phase, "wave": wave, "settled_or_previously_attempted": n,
            "scheduled_jobs": len(plan["jobs"]), "wave_opened": opened.isoformat(), "usage": cgroup_usage()}, replace=True)
    progress(existing)
    missing = [s for s in plan["jobs"] if not (folder / "jobs" / s["name"]).exists()]
    cap = config["human_wall_seconds" if phase == "human" else "pair_wall_seconds"]
    args = [(root, freeze_pin, plan_ref["sha256"], phase, wave, s["name"], ledger_file, ledger_id,
             end.isoformat(), cap) for s in missing]
    failures = {}
    if args:
        with ProcessPoolExecutor(max_workers=config["concurrency"], mp_context=multiprocessing.get_context("spawn")) as pool:
            def execute(items, settled):
                jobs = {pool.submit(supervise, a): a[5] for a in items}
                for count, future in enumerate(as_completed(jobs), settled + 1):
                    try:
                        future.result()
                    except Exception as error:
                        failures[jobs[future]] = repr(error)
                    progress(count)
            if phase == "screen" and wave == 1:
                from kenggo.calibration_analysis import read_pair
                frozen = read_json(root / "freeze.json", freeze_pin)
                profiles = read(frozen["profiles"])
                first = {"12k--margin2", "6k--six", "1k--raw"}
                probes = [a for a in args if a[5] in first]
                execute(probes, existing)
                successes = 0
                for spec in (s for s in plan["jobs"] if s["name"] in first):
                    entry = wave_receipt(folder, spec)
                    rows, good = read_pair(entry, spec, frozen, config, profiles[spec["rank"]][spec["arm"]], deep=True)
                    successes += bool(good and len(rows) == 2 and all(r["verified"] for r in rows))
                if successes < 2:
                    raise RuntimeError("First scheduled pairs did not demonstrate end-to-end native replay")
                execute([a for a in args if a[5] not in first], existing + len(probes))
            else:
                execute(args, existing)
    receipt = {"phase": phase, "wave": wave, "plan": plan_ref, "opened_utc": opened.isoformat(),
               "closed_utc": now().isoformat(), "wall_seconds": (now()-opened).total_seconds(),
               "usage_before": before, "usage_after": cgroup_usage(), "controller_errors": failures,
               "jobs": [wave_receipt(folder, s) for s in plan["jobs"]]}
    store(folder / "done.json", receipt)
    return receipt


def run(root, freeze_pin, resume=False):
    from kenggo.calibration_analysis import select
    frozen = read_json(root / "freeze.json", freeze_pin)
    config = read(frozen["config"])
    check_host(config)
    if frozen["source"] != _source_identity() or now() >= phase_end(config, "confirmation"):
        raise ValueError("The original source and remaining match window are required")
    ids = read(frozen["seeds"])
    usage = cgroup_usage()
    invocation = os.environ.get("INVOCATION_ID", "")
    if len(invocation) != 32 or usage["path"].rsplit("/", 1)[-1] != UNIT:
        raise ValueError("Use the named resource-accounted systemd service")
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = root / "invocations"
        history.mkdir(exist_ok=True)
        if (root / "production-stop.json").exists() or bool(list(history.glob("*.json"))) != resume:
            raise ValueError("Only an explicitly resumed unfinished invocation may reuse the run")
        store(history / (invocation + ".json"), {"freeze_sha256": freeze_pin, "pid": os.getpid(),
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(), "usage": usage,
              "affinity": sorted(os.sched_getaffinity(0)), "resume": resume})
        execute_wave(root, freeze_pin, config, make_plan(config, ids, "human", 0), invocation)
        selection = None
        for phase in ("screen", "confirmation"):
            if phase == "confirmation":
                selection_path = root / "selection.json"
                if selection_path.exists():
                    selection = load(selection_path)
                else:
                    selection = select(root, frozen)
                    store(selection_path, selection)
            stage_path = root / (phase + "-closed.json")
            if stage_path.exists():
                for receipt in load(stage_path)["waves"]:
                    read(receipt)
                continue
            durations = []
            receipts = []
            for wave in range(1, config[f"{phase}_rounds"] + 1):
                dest = batch_folder(root, phase, wave)
                remaining = (phase_end(config, phase) - now()).total_seconds()
                if not (dest / "plan.json").exists() and not budget_allows_wave(
                        durations, remaining, config["wave_cost_multiplier"], config["stage_reserve_seconds"]):
                    break
                if (shutil.disk_usage(root).free < 3 * 1024**3 or
                        sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) > config["output_guard_bytes"]):
                    raise ValueError("Study output reached the storage guard")
                chosen = selection["selected"] if selection else None
                done = execute_wave(root, freeze_pin, config, make_plan(config, ids, phase, wave, chosen), invocation)
                durations.append(done["wall_seconds"])
                receipts.append(reference(dest / "done.json"))
                if (remaining > config["stage_reserve_seconds"] and
                        all(row["result"] is None and row["partial"] is None for row in done["jobs"])):
                    raise RuntimeError("No pair published evidence in the admitted wave")
            store(stage_path, {"phase": phase, "closed_utc": now().isoformat(), "waves": receipts,
                               "durations_seconds": durations})
        store(root / "production-stop.json", {"freeze_sha256": freeze_pin, "selection": reference(root / "selection.json"),
              "stages": [reference(root / (p + "-closed.json")) for p in ("screen", "confirmation")],
              "usage": cgroup_usage(), "gpu_seconds": 0, "invocation": invocation})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("config", type=Path)
    p.add_argument("pin")
    p.add_argument("output", type=Path)
    p = sub.add_parser("run")
    p.add_argument("output", type=Path)
    p.add_argument("pin")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("worker")
    p.add_argument("output", type=Path)
    p.add_argument("pin")
    p.add_argument("phase", choices=("human", "screen", "confirmation"))
    p.add_argument("wave", type=int)
    p.add_argument("plan_pin")
    p.add_argument("name")
    p.add_argument("end", type=datetime.fromisoformat)
    a = parser.parse_args()
    if a.op == "prepare":
        print(prepare(a.config, a.pin, a.output.resolve()))
    elif a.op == "run":
        run(a.output.resolve(), a.pin, a.resume)
    else:
        cell_worker(a.output.resolve(), a.pin, a.phase, a.wave, a.plan_pin, a.name, a.end)


if __name__ == "__main__":
    main()
