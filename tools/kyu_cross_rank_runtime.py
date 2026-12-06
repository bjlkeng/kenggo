"""Read the self-play service identity and meter bounded auxiliary work locally."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from kyu_calibration_status import process_identity


ROOT = Path(__file__).resolve().parents[1]
UNIT = "kenggo-e4-cross-rank-selfplay-20261206.service"
CPUS = [0, 1, 2, 3, 6, 7, 8, 9]
MASK = " ".join(map(str, CPUS))
START = "2026-12-06T02:00:00Z"
END = "2026-12-07T14:00:00Z"
GPU = "NVIDIA GeForce RTX 3090"
FIELDS = ("Id", "LoadState", "ActiveState", "SubState", "Result", "MainPID", "InvocationID", "CPUUsageNSec",
          "CPUAffinity", "ControlGroup", "NRestarts", "Restart", "KillMode", "ExecMainStatus", "RemainAfterExit",
          "RuntimeMaxUSec", "ExecMainStartTimestampMonotonic", "ExecMainExitTimestampMonotonic", "ExecStart",
          "ExecMainPID")


def now():
    return datetime.now(timezone.utc)


def remaining(stamp):
    return (datetime.fromisoformat(stamp.replace("Z","+00:00")) - now()).total_seconds()


def fingerprint(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path, pin=None):
    data = Path(path).read_bytes()
    if pin is not None and sha256(data).hexdigest() != pin:
        raise ValueError(f"SHA256 differs for {path}")
    return json.loads(data)


def create(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def unit_fields():
    out = subprocess.run(["systemctl", "--user", "show", UNIT, *["--property="+k for k in FIELDS]],
                         text=True, capture_output=True)
    values = dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)
    if out.returncode and values.get("LoadState") != "not-found":
        raise RuntimeError(out.stderr.strip() or "Could not read systemd")
    return values


def clock_identity():
    return {"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "utc": now().isoformat(), "monotonic_s": time.monotonic()}


def status(run, freeze_pin):
    read(run/"freeze.json", freeze_pin)
    system = unit_fields()
    report = {**clock_identity(), "service": system, "freeze_sha256": freeze_pin}
    invocation = system.get("InvocationID")
    main = int(system.get("MainPID", "0"))
    if main:
        proc = process_identity(main)
        saved = run/"invocations"/f"{invocation}.json"
        if proc and saved.is_file():
            identity = read(saved)
            proc["matches_launch"] = (report["boot_id"] == identity["boot_id"] and
                                      all(proc[k] == identity["process"][k] for k in ("pid","start_ticks","cgroup","argv")))
        report["controller"] = proc
    group = system.get("ControlGroup")
    if group:
        group_dir = Path("/sys/fs/cgroup") / group.lstrip("/")
        members = set()
        for file in group_dir.rglob("cgroup.procs"):
            members.update(int(x) for x in file.read_text().split())
        report["service_pids"] = sorted(members)
        report["outside_approved_affinity"] = []
        for pid in sorted(members):
            try:
                if not os.sched_getaffinity(pid) <= set(CPUS):
                    report["outside_approved_affinity"].append(pid)
            except ProcessLookupError:
                continue
    games = run/"games"
    report["attempted"] = 0
    report["saved_receipts"] = 0
    active = []
    if games.is_dir():
        for game in games.iterdir():
            if not game.is_dir():
                continue
            report["attempted"] += 1
            if (game/"receipt.json").is_file():
                report["saved_receipts"] += 1
            else:
                active.append(game)
    report["open_game_directories"] = sorted(p.name for p in active)
    report["recent_progress"] = {}
    for p in sorted(active, key=lambda p:p.stat().st_mtime, reverse=True)[:4]:
        f = p/"progress.json"
        if f.is_file():
            report["recent_progress"][p.name] = read(f)
    for key, name in (("progress","progress.json"), ("cost_checkpoint","cost-checkpoint.json"),
                      ("production_stop","production-stop.json")):
        if (run/name).is_file():
            report[key] = read(run/name)
    return report


def early_identity(run, pin, report, start):
    system = report["service"]
    requests = sorted((run / "launch-requests").glob("request-*.json"), reverse=True)
    for path in requests:
        request = read(path)
        argv = request["argv"]
        tail = ["run", str(run), "--freeze-sha256", pin] + (["--resume"] if request["resume"] else [])
        if (request["boot_id"] == report["boot_id"] and request["freeze_sha256"] == pin and
                0 <= request["monotonic_s"] <= start / 1e6 and system.get("Id") == UNIT and
                len(argv) == 2 + len(tail) and Path(argv[1]).name == "run_cross_rank_selfplay.py" and
                argv[2:] == tail and " ; argv[]=" + " ".join(argv) + " ;" in system.get("ExecStart", "")):
            return {"boot_id": report["boot_id"], "utc": request["utc"], "freeze_sha256": pin,
                    "request": path.name, "request_sha256": fingerprint(path), "systemd": system,
                    "source": "retained_systemd_after_early_exit"}
    raise ValueError("The stopped service does not match a saved original launch request")


def settle(run, freeze_pin):
    report = status(run, freeze_pin)
    sysunit = report["service"]
    inv = sysunit.get("InvocationID")
    if (not inv or sysunit.get("MainPID") != "0"
            or sysunit.get("SubState") not in ("exited","failed","dead") or report.get("service_pids")
            or not sysunit.get("CPUUsageNSec","").isdigit()):
        raise ValueError("Settling requires a stopped, identified, metered service with no descendants")
    start, stop = [int(sysunit[k]) for k in ("ExecMainStartTimestampMonotonic","ExecMainExitTimestampMonotonic")]
    if not 0 < start < stop:
        raise ValueError("Missing or inconsistent service duration")
    saved_identity = run / "invocations" / f"{inv}.json"
    if not saved_identity.exists():
        identity = early_identity(run, freeze_pin, report, start)
        saved_identity.parent.mkdir(exist_ok=True)
        create(saved_identity, identity)
    identity = read(saved_identity)
    if identity["freeze_sha256"] != freeze_pin or identity["boot_id"] != report["boot_id"]:
        raise ValueError("Service identity differs from the frozen invocation")
    if not (run / "origin.json").exists() and "request" in identity:
        request = read(run / "launch-requests" / identity["request"], identity["request_sha256"])
        if request["resume"]:
            raise ValueError("Missing the original start before a later invocation")
        create(run / "origin.json", {"utc": request["utc"], "monotonic_s": request["monotonic_s"],
               "boot_id": request["boot_id"], "freeze_sha256": freeze_pin,
               "source_commit": read(run / "freeze.json", freeze_pin)["source_commit"], "source": "retained_launch_request"})
    receipt = {"freeze_sha256":freeze_pin, "service":sysunit, "boot_id":report["boot_id"],
               "cpu_ns":int(sysunit["CPUUsageNSec"]), "gpu_reserved_seconds":(stop-start)/1_000_000,
               "scope":"Systemd invocation wall time on the reserved RTX 3090 and CPU for its whole cgroup."}
    dest = run/"accounting"/f"service-{inv}.json"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        old = read(dest)
        if any(old[k] != receipt[k] for k in ("freeze_sha256","boot_id","cpu_ns","gpu_reserved_seconds")):
            raise ValueError("Settled service counters changed")
    else:
        create(dest, receipt)
    return {"settled":str(dest), "sha256":fingerprint(dest), "cpu_ns":receipt["cpu_ns"],
            "gpu_reserved_seconds":receipt["gpu_reserved_seconds"]}


def terminal(run, freeze_pin):
    """Seal a stopped service whose controller could not write its final record."""
    frozen = read(run / "freeze.json", freeze_pin)
    plan = read(run / "schedule.json", frozen["schedule"]["sha256"])
    scheduled = {s["id"] for s in plan["slots"]}
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = settle(run, freeze_pin)
        latest = read(saved["settled"], saved["sha256"])
        inv = latest["service"]["InvocationID"]
        dest = run / "production-stop.json"
        if dest.exists():
            old = read(dest)
            if (old["freeze_sha256"], old["invocation"]) != (freeze_pin, inv):
                raise ValueError("The stop record belongs to another service")
            return old
        attempted = {p.name for p in (run / "games").glob("*") if p.is_dir()}
        if not attempted <= scheduled:
            raise ValueError("Game directories differ from the frozen schedule")
        reason = "game_deadline" if remaining(frozen["game_deadline_utc"]) <= 0 else "stopped_without_controller_receipt"
        stop = {**clock_identity(), "freeze_sha256": freeze_pin, "reason": reason, "invocation": inv,
                "scheduled": len(scheduled), "attempted": len(attempted), "service_result": latest["service"]["Result"],
                "settled_service_sha256": saved["sha256"], "terminal_source": "external_after_service_stop"}
        create(dest, stop)
        return stop


def run_aux(run, name, device, limit, command):
    if not name.replace("-","").isalnum() or device not in ("cpu","gpu") or not command:
        raise ValueError("Provide an operation name, device and command")
    limit = min(limit, int(remaining(END))-20)
    if limit <= 0 or (run/"operations"/name).exists():
        raise ValueError("This operation needs an unused name and time remaining within the approved window")
    operation = [sys.executable, str(Path(__file__).resolve()), "meter", str(run), name, device, str(limit), *command]
    cmd = ["systemd-run", "--user", "--quiet", "--wait", "--collect", "--unit=kenggo-xrank-aux-"+name,
           "--working-directory="+str(Path.cwd()), "-p","Type=exec","-p","CPUAffinity="+MASK,"-p","CPUAccounting=yes",
           "-p","KillMode=control-group","-p","Restart=no","-p","TimeoutStopSec=5s","-p",f"RuntimeMaxSec={limit+10}s",
           *operation]
    return subprocess.run(cmd).returncode


def meter(run, name, device, limit, command):
    group = Path("/proc/self/cgroup").read_text().split("0::",1)[1].strip()
    if (Path(group).name != "kenggo-xrank-aux-"+name+".service" or sorted(os.sched_getaffinity(0)) != CPUS
            or not os.environ.get("INVOCATION_ID")):
        raise ValueError("Auxiliary work requires its own four-core systemd unit")
    dest = run/"operations"/name
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0" if device=="gpu" else "", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               KENGGO_KATAGO_REFERENCE=str(ROOT/".cache/katago-reference-komi-study/katago-reference"),
               UV_CACHE_DIR=str(ROOT/".cache/uv"), UV_PYTHON_INSTALL_DIR=str(ROOT/".cache/python"))
    initial = {**clock_identity(), "invocation":env["INVOCATION_ID"], "affinity":CPUS, "device":device,
               "command":command, "cwd":str(Path.cwd()), "limit_s":limit, "unit":Path(group).name}
    create(dest/"start.json",initial)
    cpu_file = Path("/sys/fs/cgroup") / group.lstrip("/") / "cpu.stat"
    result = 1
    gpu_lease = None
    try:
        if device=="gpu":
            gpu_lease = (run/"gpu.lock").open("a")
            fcntl.flock(gpu_lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (dest/"stdout.log").open("xb") as stdout, (dest/"stderr.log").open("xb") as stderr:
            result = subprocess.run(["timeout","--kill-after=4s",str(limit),*command],env=env,
                                    stdout=stdout,stderr=stderr).returncode
    finally:
        if gpu_lease is not None:
            gpu_lease.close()
        elapsed = time.monotonic()-initial["monotonic_s"]
        usage = dict(line.split() for line in cpu_file.read_text().splitlines())
        create(dest/"receipt.json", {**initial,"exit":result,"ended_utc":now().isoformat(),"wall_s":elapsed,
                                     "gpu_reserved_seconds":elapsed if device=="gpu" else 0,"cpu_us":int(usage["usage_usec"])})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for name in ("status","settle","terminal"):
        p = subs.add_parser(name)
        p.add_argument("run",type=Path)
        p.add_argument("--freeze-sha256",required=True)
    for name in ("aux","meter"):
        p = subs.add_parser(name)
        p.add_argument("run",type=Path)
        p.add_argument("label")
        p.add_argument("device",choices=("gpu","cpu"))
        p.add_argument("limit",type=int)
        p.add_argument("command",nargs=argparse.REMAINDER)
    a = parser.parse_args()
    if a.action in ("aux","meter"):
        fn = run_aux if a.action=="aux" else meter
        return fn(a.run.resolve(),a.label,a.device,a.limit,a.command)
    fn = {"status":status,"settle":settle,"terminal":terminal}[a.action]
    print(json.dumps(fn(a.run.resolve(),a.freeze_sha256),indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
