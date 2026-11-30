"""Bounded setup checks and live health reads within the history16 allowance."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kenggo.history16_study import BUDGET_ID, LIMITS, OUTPUT, ROOT
from kenggo.history_runtime import process
from kenggo.pilot_jobs import JobLimits, _usage, run_job
from kenggo.resource_ledger import BudgetLedger


def allowance(directory):
    directory = Path(directory).resolve()
    if directory != (ROOT / OUTPUT).resolve():
        raise ValueError("Use the one history16 output and existing allowance")
    saved = json.loads((directory / "allowance.json").read_text())
    if saved["schema"] != "e3_history16_allowance_v1" or saved["budget_id"] != BUDGET_ID or saved["limits"] != LIMITS:
        raise ValueError("The fixed allowance changed")
    deadline = datetime.fromisoformat(saved["deadline_utc"])
    launch = datetime.fromisoformat(saved["launch_utc"])
    if deadline.tzinfo is None or launch.tzinfo is None or (deadline-launch).total_seconds() != LIMITS["wall_seconds"]:
        raise ValueError("The fixed deadline changed")
    remaining = (deadline-datetime.now(timezone.utc)).total_seconds()
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() == saved["boot_id"]:
        remaining = min(remaining, LIMITS["wall_seconds"]-time.monotonic()+saved["monotonic_launch"])
    return saved, remaining


def auxiliary(directory, label, command, *, wall=120, cpu=120, gpu=False, output_bytes=128*1024**2):
    saved, remaining = allowance(directory)
    directory = Path(directory).resolve()
    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in label):
        raise ValueError("Use a simple unique label")
    limits = JobLimits(wall, cpu, output_bytes)
    ledger = BudgetLedger.open(directory / "resources.json", budget_id=BUDGET_ID, gpu_seconds=LIMITS["gpu_seconds"])
    snapshot = ledger.snapshot()
    charged = sum(e["cpu_seconds"] for e in snapshot["state"]["entries"])
    if remaining <= wall+120 or charged+cpu+600 >= LIMITS["cpu_seconds"]:
        raise TimeoutError("The existing allowance cannot fund this check")
    overhead = "auxiliary-"+label+"-overhead"
    ledger.reserve(overhead, estimate_gpu_seconds=0, shutdown_gpu_seconds=0,
                   metadata={"purpose": "check startup and finalization", "conservative_cpu_seconds": 60})
    started = time.process_time()
    status, reason = "failed", "Check did not finish"
    try:
        result = run_job(command, directory / "auxiliary" / label, cwd=ROOT, limits=limits, ledger=ledger,
            run_id="auxiliary-"+label, arm_shares={"shared": 1}, device="0" if gpu else None,
            environment=dict(os.environ, CUDA_VISIBLE_DEVICES="0" if gpu else "", OMP_NUM_THREADS="1",
                             MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", UV_OFFLINE="1",
                             CUBLAS_WORKSPACE_CONFIG=":4096:8"), metadata={"purpose": "bounded verification or health"})
        status, reason = result["status"], result["reason"]
    finally:
        ledger.record(overhead, allocations=[], outcome=status, reason=reason, arm_shares={"shared": 1},
                      cpu_seconds=60+time.process_time()-started, wall_seconds=0)
    print(json.dumps({"status": status, "reason": reason, "costs": result["costs"],
                      "output": str(directory / "auxiliary" / label)}))
    return result


def snapshot(directory):
    directory = Path(directory)
    session = json.loads((directory / "session.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    result = {"observed_utc": datetime.now(timezone.utc).isoformat(),
              "session": session, "status": progress["status"], "active_stage": progress.get("active_stage"),
              "failed_attempts": progress.get("failed_attempts", []),
              "controller": process(session["controller_identity"]["pid"]),
              "trials": [{k: t.get(k) for k in ("id", "status", "completed_rounds", "stop_reason")}
                         for t in progress["trials"]]}
    result["systemd"] = subprocess.check_output(["systemctl", "--user", "show", session["service_unit"],
        "--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStartTimestamp,Result,ExecMainStatus"],
        text=True, timeout=10)
    result["source_status"] = subprocess.check_output(["git", "status", "--short", "--branch"], cwd=ROOT, text=True, timeout=10)
    result["source_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10).strip()
    active = progress.get("active_stage")
    if active:
        worker = directory / active / "worker"
        job_path = worker / "job.json"
        if job_path.is_file():
            job = json.loads(job_path.read_text())
            result["active_job"] = job
            if job.get("pid"):
                samples = []
                for index in range(2):
                    cpu, rss, pids = _usage(job["pid"])
                    samples.append({"process": process(job["pid"]), "tree_cpu_seconds": cpu,
                                    "tree_rss_bytes": rss, "pids": sorted(pids)})
                    if index == 0:
                        time.sleep(3)
                result["worker_samples"] = samples
        training = worker / "training_progress.json"
        if training.is_file():
            saved = json.loads(training.read_text())
            result["training"] = {k: saved.get(k) for k in
                ("status", "completed_updates", "attempted_updates", "uncertain_updates")}
        ranks = {}
        for rank in ("12k", "9k", "6k", "3k", "1k"):
            rank_root = worker / rank
            if (rank_root / "progress.json").is_file():
                ranks[rank] = json.loads((rank_root / "progress.json").read_text())
                records = rank_root / "matches"
                ranks[rank]["saved_record_files"] = sum(p.name not in ("schedule.json", "budget.json", "run.json")
                    for p in records.glob("*.json")) if records.exists() else 0
        if ranks:
            result["ranks"] = ranks
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("health", "snapshot", "verify"))
    parser.add_argument("study")
    parser.add_argument("--label")
    parser.add_argument("--wall", type=float, default=120)
    parser.add_argument("--cpu", type=float, default=120)
    parser.add_argument("--gpu", action="store_true")
    args, command = parser.parse_known_args()
    if args.mode == "snapshot":
        snapshot(args.study)
        return
    if not args.label:
        parser.error("An accounted check requires a unique --label")
    if args.mode == "health":
        if command or args.gpu:
            parser.error("Health accepts no custom command or GPU allocation")
        command = [sys.executable, "-m", "kenggo.history16_runtime", "snapshot", str(Path(args.study).resolve())]
    elif command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("Verify requires an argument vector after --")
    result = auxiliary(args.study, args.label, command, wall=args.wall, cpu=args.cpu, gpu=args.gpu)
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
