"""Read a small live calibration status or save its settled systemd CPU counter."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


UNIT = "kenggo-e4-kyu-calibration-20261203.service"
FIELDS = ("ActiveState", "SubState", "Result", "MainPID", "InvocationID", "CPUUsageNSec",
          "CPUAffinity", "ControlGroup", "NRestarts", "RuntimeMaxUSec", "KillMode", "Restart", "ExecMainStatus")


def process_identity(pid):
    proc = Path("/proc") / str(pid)
    try:
        fields = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        return {
            "pid": pid,
            "start_ticks": int(fields[19]),
            "cpu_ticks": int(fields[11]) + int(fields[12]),
            "affinity": sorted(os.sched_getaffinity(pid)),
            "cgroup": proc.joinpath("cgroup").read_text().strip().split("0::", 1)[1],
            "argv": proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0"),
        }
    except (FileNotFoundError, ProcessLookupError):
        return None


def status(run, freeze_pin):
    frozen = (run / "freeze.json").read_bytes()
    if sha256(frozen).hexdigest() != freeze_pin:
        raise ValueError("The requested freeze differs from the run")
    cmd = ["systemctl", "--user", "show", UNIT, *["--property=" + field for field in FIELDS]]
    result = subprocess.run(cmd, capture_output=True, text=True)
    system = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    report = {"utc": datetime.now(timezone.utc).isoformat(), "unit": UNIT, "system": system,
              "freeze_sha256": freeze_pin, "stopped": (run / "production-stop.json").is_file()}
    if int(system.get("MainPID", 0)):
        controller = process_identity(int(system["MainPID"]))
        launch_path = run / "actual-launch.json"
        if controller and launch_path.is_file():
            launch = json.loads(launch_path.read_text())
            if system["InvocationID"] == launch["systemd"]["InvocationID"]:
                boot = json.loads((run / "launch-request.json").read_text())["boot_id"]
                controller["identity_matches_launch"] = (
                    boot == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                    and controller["pid"] == int(launch["systemd"]["MainPID"])
                    and controller["start_ticks"] == launch["start_ticks"]
                    and controller["argv"] == launch["actual_argv"]
                    and controller["cgroup"] == system["ControlGroup"]
                )
        report["controller"] = controller
    group = system.get("ControlGroup")
    if group:
        allowed = {0, 1, 2, 6, 7, 8}
        affinity_counts = {}
        outside = []
        for members in (Path("/sys/fs/cgroup") / group.lstrip("/")).rglob("cgroup.procs"):
            for value in members.read_text().split():
                pid = int(value)
                try:
                    mask = os.sched_getaffinity(pid)
                except ProcessLookupError:
                    continue
                key = ",".join(map(str,sorted(mask)))
                affinity_counts[key] = affinity_counts.get(key,0) + 1
                if not mask <= allowed:
                    outside.append(pid)
        report.update(process_affinities=affinity_counts, outside_approved_cores=outside)
    current = run / "progress.json"
    if current.exists():
        progress = json.loads(current.read_text())
        phase, wave = progress["phase"], progress["wave"]
        jobs = run / phase / f"wave-{wave:03d}" / "jobs"
        rows = []
        for path in sorted(jobs.glob("*/job.json")):
            job = json.loads(path.read_text())
            if int(system.get("MainPID", 0)) and job["status"] == "running":
                worker = process_identity(job["pid"])
                if worker:
                    worker["identity_matches"] = (worker["argv"] == job["command"]
                        and freeze_pin in worker["argv"] and job["run_id"] == path.parent.name
                        and worker["cgroup"] == system.get("ControlGroup"))
                    rows.append(dict(worker, job=path.parent.name))
        if phase == "human":
            report["human_row_file_bytes"] = {
                p.parents[1].name: p.stat().st_size for p in jobs.glob("*/worker/rows.jsonl")
            }
        report.update(progress=progress, running=rows,
            current_original_games=sum(1 for _ in jobs.glob("*/worker/matches/s[0-9]*.json")),
            current_native_receipts=sum(1 for _ in jobs.glob("*/worker/slots/s[0-9]*.json")),
            completed_screen_waves=len(list((run/"screen").glob("wave-*/done.json"))),
            completed_confirmation_waves=len(list((run/"confirmation").glob("wave-*/done.json"))))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--save-settled-service", type=Path)
    a = parser.parse_args()
    report = status(a.run.resolve(), a.freeze_sha256)
    if a.save_settled_service:
        unit = report["system"]
        if (unit.get("MainPID") != "0" or not unit.get("CPUUsageNSec", "").isdigit()
                or not unit.get("InvocationID") or unit.get("SubState") not in ("exited", "failed", "dead")
                or report.get("running") or not (a.run/"invocations"/(unit["InvocationID"]+".json")).is_file()):
            raise ValueError("A stopped, charged invocation must be available for export")
        report["cpu_usage_nsec"] = int(unit["CPUUsageNSec"])
        a.save_settled_service.parent.mkdir(parents=True, exist_ok=True)
        with a.save_settled_service.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
