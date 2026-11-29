"""Meter bounded CPU health/verification commands against the existing study."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kenggo.checkpoints import read_json
from kenggo.pilot_jobs import JobLimits, run_job
from kenggo.resource_ledger import BudgetLedger


ROOT = Path(__file__).resolve().parents[2]
UNIT = "kenggo-e3-history-20261129.service"


def process(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "startticks": int(fields[19]), "state": fields[0],
                "cpu_seconds": sum(int(fields[i]) for i in (11, 12)) / os.sysconf("SC_CLK_TCK")}
    except (OSError, ValueError, IndexError):
        return {"pid": pid, "state": "absent"}


def snapshot(directory):
    directory = Path(directory)
    session = json.loads((directory / "session.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    result = {"observed_utc": datetime.now(timezone.utc).isoformat(), "session": session,
              "status": progress["status"], "active_stage": progress.get("active_stage"),
              "failed_attempts": progress.get("failed_attempts", []), "trials": []}
    result["systemd"] = subprocess.run(["systemctl", "--user", "show", session.get("service_unit", UNIT),
        "--property=ActiveState,SubState,MainPID,InvocationID,ExecMainStartTimestamp,Result,ExecMainStatus"],
        capture_output=True, text=True, timeout=10).stdout
    result["source_status"] = subprocess.check_output(
        ["git", "status", "--short", "--branch"], cwd=ROOT, timeout=10, text=True)
    result["source_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, timeout=10, text=True).strip()
    result["controller"] = process(session["controller_identity"]["pid"])
    active = progress.get("active_stage")
    if active:
        worker = directory / active / "worker"
        job = json.loads((worker / "job.json").read_text()) if (worker / "job.json").exists() else {}
        result["active_job"] = job
        pid = job.get("pid")
        if pid:
            first = process(pid)
            time.sleep(3)
            second = process(pid)
            result["worker_process_samples"] = [first, second]
        filename = worker / "training_progress.json"
        if filename.exists():
            saved = json.loads((filename).read_text())
            result["worker_progress"] = {key: saved.get(key) for key in
                ("status", "reason", "completed_updates", "attempted_updates", "uncertain_updates", "progress")}
    for trial in progress.get("trials", []):
        item = {key: trial.get(key) for key in ("id", "status", "completed_rounds", "stop_reason")}
        if trial.get("training"):
            stage = trial["training"][-1]["stage"]
            if stage.get("summary"):
                summary = read_json(stage["summary"]["path"], stage["summary"]["sha256"])
                if summary.get("commits"):
                    ref = summary["commits"][-1]
                    commit = read_json(ref["path"], ref["sha256"])
                    ref = commit["metrics"]
                    item["latest_measurement"] = read_json(ref["path"], ref["sha256"])
        result["trials"].append(item)
    print(json.dumps(result, sort_keys=True))


def auxiliary(directory, label, command, *, wall=120, cpu=120, output_bytes=64 * 1024**2):
    directory = Path(directory).resolve()
    session = json.loads((directory / "session.json").read_text())
    if (session["schema"] != "e3_history_study_v1" or not label
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in label)):
        raise ValueError("An auxiliary command needs an existing history study and a simple unique label")
    plan = read_json(session["plan"]["path"], session["plan"]["sha256"])
    ledger = BudgetLedger.open(session.get("ledger_path", directory / "resources.json"),
                               budget_id=plan["budget_id"], gpu_seconds=session["limits"]["gpu_seconds"])
    remaining = (datetime.fromisoformat(session["deadline_utc"]) - datetime.now(timezone.utc)).total_seconds()
    anchor = session["controller_identity"]
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() == anchor["boot_id"]:
        remaining = min(remaining, session["limits"]["wall_seconds"] - time.monotonic() + anchor["monotonic_launch"])
    charged = sum(entry["cpu_seconds"] for entry in ledger.snapshot()["state"]["entries"])
    if (remaining <= wall + 120 or charged + cpu + 600 >= session["limits"]["cpu_seconds"]):
        raise TimeoutError("The original allowance cannot fund this auxiliary command")
    output = directory / "auxiliary" / label
    overhead = "auxiliary-" + label + "-overhead"
    ledger.reserve(overhead, estimate_gpu_seconds=0, shutdown_gpu_seconds=0,
                   metadata={"purpose": "auxiliary startup and finalization", "conservative_cpu_seconds": 60})
    started = time.process_time()
    outcome, reason = "failed", "Auxiliary command did not finish"
    try:
        result = run_job(command, output, cwd=ROOT, limits=JobLimits(wall, cpu, output_bytes), ledger=ledger,
            run_id="auxiliary-" + label, arm_shares={"shared": 1},
            environment=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                             MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", UV_OFFLINE="1"),
            metadata={"purpose": "bounded health or final verification", "study_deadline": session["deadline_utc"]})
        outcome, reason = result["status"], result["reason"]
    finally:
        ledger.record(overhead, allocations=[], outcome=outcome, reason=reason, arm_shares={"shared": 1},
            cpu_seconds=60 + time.process_time() - started, wall_seconds=0)
    print(json.dumps({"status": result["status"], "reason": result["reason"],
                      "costs": result["costs"], "output": str(output)}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("health", "snapshot", "verify"))
    parser.add_argument("study")
    parser.add_argument("--label")
    parser.add_argument("--wall", type=float, default=120)
    parser.add_argument("--cpu", type=float, default=120)
    args, command = parser.parse_known_args()
    if args.mode == "snapshot":
        snapshot(args.study)
        return
    if not args.label:
        parser.error("--label is required for an accounted command")
    if args.mode == "health":
        if command:
            parser.error("health takes no command")
        command = [sys.executable, "-m", "kenggo.history_runtime", "snapshot", str(Path(args.study).resolve())]
    elif command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("verify requires a command after --")
    result = auxiliary(args.study, args.label, command, wall=args.wall, cpu=args.cpu)
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
