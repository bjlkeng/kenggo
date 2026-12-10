"""Launch, inspect and account for the joint calibration on its original clock."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

from kyu_calibration_status import process_identity
from kyu_cross_rank_runtime import CPUS, GPU, MASK, clock_identity, create, fingerprint, now, read, remaining


ROOT = Path(__file__).resolve().parents[1]
STUDY = "e4-joint-calibration-2026-12-06"
UNIT = "kenggo-e4-joint-calibration-20261206.service"
AUX_PREFIX = "kenggo-joint-aux-"
START = "2026-12-06T19:35:00Z"
GAME_END = "2026-12-09T13:35:00Z"
END = "2026-12-09T19:35:00Z"
HUMAN_COST_PIN = "a028839067eb06c6526b36eebd153a827c87c15147bacb5fc653784952eb1396"
TECHNICAL_COST_PIN = "7c52d4a1b945674d70e7a8cad4e6b0b250a8a3cf0cd4fe447535693d6d17302c"
DECK_TIME_PIN = "a50d8c9d33d298e31162badc9401af601732e67004da8720dab6d5174e2ce062"
FIELDS = ("Id", "LoadState", "ActiveState", "SubState", "Result", "MainPID", "ExecMainPID",
          "InvocationID", "ControlGroup", "TasksCurrent", "CPUAccounting", "CPUUsageNSec",
          "CPUAffinity", "CPUQuotaPerSecUSec", "ExecMainStatus", "ExecMainCode",
          "ExecMainStartTimestampMonotonic", "ExecMainExitTimestampMonotonic", "Restart",
          "NRestarts", "KillMode", "RemainAfterExit", "RuntimeMaxUSec", "TimeoutStopUSec")
PROPERTIES = ("Type=exec", "Slice=app.slice", "Restart=no", "RemainAfterExit=yes", "KillMode=control-group",
              "TimeoutStopSec=3s", "CPUAccounting=yes", "CPUAffinity=" + MASK,
              "CPUQuota=400%", "RestrictAddressFamilies=AF_UNIX AF_NETLINK")


def unit_fields(unit=UNIT):
    result = subprocess.run(["systemctl", "--user", "show", unit, *["-p" + key for key in FIELDS]],
                            capture_output=True, text=True, timeout=10)
    values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    if result.returncode and values.get("LoadState") != "not-found":
        raise RuntimeError(result.stderr.strip() or "Could not inspect systemd")
    return values


def _active_pids(service):
    group = service.get("ControlGroup", "")
    unit = service.get("Id")
    if not unit or not re.fullmatch(r"[a-z0-9-]+\.service", unit):
        raise ValueError("Missing or invalid systemd unit identity")
    if not group:
        # An exited transient unit can release its ControlGroup property before accounting is captured.
        uid = os.getuid()
        group = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}"
    if not group.startswith("/") or Path(group).name != unit or ".." in Path(group).parts:
        raise ValueError("Unexpected systemd cgroup path")
    path = Path("/sys/fs/cgroup") / group.lstrip("/")
    pids = set()
    for file in path.rglob("cgroup.procs"):
        try:
            pids.update(int(value) for value in file.read_text().split())
        except FileNotFoundError:
            continue
    return sorted(pids)


def _freeze(run, pin):
    if not isinstance(pin, str) or not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("Expected a SHA256 of the original joint study freeze")
    frozen = read(run / "freeze.json", pin)
    protocol = frozen["protocol"]
    if (frozen["schema"] != "kyu_joint_freeze_v1" or protocol["bead"] != "kenggo-0nb.9"
            or (protocol["start_utc"], protocol["game_cutoff_utc"], protocol["deadline_utc"])
                != (START, GAME_END, END)
            or protocol["four_core_affinity"] != CPUS or protocol["gpu"] != GPU):
        raise ValueError("Freeze differs from the original joint calibration allowance")
    return frozen


@contextmanager
def _admission(run):
    with (run / "admission.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _environment(device):
    return {"PYTHONPATH": str(ROOT / "src"), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "0" if device == "gpu" else "", "NVIDIA_TF32_OVERRIDE": "0",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "UV_OFFLINE": "1", "UV_CACHE_DIR": str(ROOT / ".cache/uv"),
            "UV_PYTHON_INSTALL_DIR": str(ROOT / ".cache/python"),
            "KENGGO_KATAGO_REFERENCE": str(ROOT / ".cache/katago-reference-komi-study/katago-reference")}


def _command(unit, cwd, limit, device, program, logs=None, *, environment=None):
    properties = [*PROPERTIES, f"RuntimeMaxSec={limit}s"]
    if logs is not None:
        properties += ["StandardOutput=file:" + str(logs / "stdout.log"),
                       "StandardError=file:" + str(logs / "stderr.log")]
    if environment is None:
        environment = _environment(device)
    return ["systemd-run", "--user", "--unit=" + unit, "--working-directory=" + str(cwd),
            *["--property=" + value for value in properties],
            *["--setenv=" + k + "=" + v for k, v in environment.items()], *program]


def _limit(seconds, deadline, *, start=START):
    if type(seconds) is not int or seconds < 1 or remaining(start) > 0:
        raise ValueError("Expected a positive wall limit inside the allowance")
    seconds = min(seconds, int(remaining(deadline)) - 20)
    if seconds < 1:
        raise ValueError("The deadline leaves insufficient launch and shutdown time")
    return seconds


def _check_no_gpu_job(run):
    technical = run / "technical-preflight-v1"
    if (technical / "start.json").exists() and not (technical / "service-accounting.json").is_file():
        raise ValueError("The original GPU preflight reservation is still open")
    for path in (run / "operations").glob("*/start.json"):
        if not path.with_name("receipt.json").exists() and read(path)["device"] == "gpu":
            raise ValueError(f"Unsettled GPU operation: {path.parent.name}")
    with (run / "gpu.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _require_absent_unit(unit):
    state = unit_fields(unit)
    if state.get("LoadState") != "not-found" or state.get("InvocationID") or _active_pids(state):
        raise ValueError(f"A retained or live systemd unit already exists: {unit}")


def launch(run, pin):
    from kyu_joint_schedule import source_identity

    frozen = _freeze(run, pin)
    if ((ROOT / "runs" / STUDY).resolve() != run or run.parents[1] == ROOT
            or frozen["source"] != source_identity() or sorted(os.sched_getaffinity(0)) != CPUS):
        raise ValueError("Launch requires the clean frozen independent clone and assigned cores")
    py = ROOT / ".cache/venvs/cuda/bin/python"
    driver = ROOT / "tools/run_kyu_joint.py"
    if not py.is_file() or not driver.is_file():
        raise ValueError("The frozen CUDA interpreter or controller is absent")
    argv = [str(py), str(driver), str(run), "--freeze-sha256", pin]
    with _admission(run):
        if any((run / name).exists() for name in ("launch-request.json", "origin.json", "production-stop.json",
                                                   "invocations", "games", "blocks", "progress.json")):
            raise ValueError("This study already has a launch request or attempted production work")
        _require_absent_unit(UNIT)
        units = subprocess.check_output(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend",
                                         "kenggo-e4-joint-calibration*.service"], text=True, timeout=10)
        if units.strip():
            raise ValueError("Another joint-calibration production unit is present")
        _check_no_gpu_job(run)
        limit = _limit(72 * 3600, GAME_END)
        command = _command(UNIT, ROOT, limit, "gpu", argv)
        request = {**clock_identity(), "unit": UNIT, "argv": argv, "freeze_sha256": pin,
                   "source": frozen["source"], "environment": _environment("gpu"),
                   "working_directory": str(ROOT), "systemd_command": command, "limit_seconds": limit}
        create(run / "launch-request.json", request)
        submitted = subprocess.run(command, capture_output=True, text=True, timeout=15)
        create(run / "launch-submission.json", {"returncode": submitted.returncode, "stdout": submitted.stdout,
                                                "stderr": submitted.stderr, **clock_identity()})
        submitted.check_returncode()
        return request


def status(run, pin):
    _freeze(run, pin)
    state = unit_fields()
    pids = _active_pids(state)
    report = {**clock_identity(), "freeze_sha256": pin, "service": state, "service_pids": pids}
    workers = [process_identity(pid) for pid in pids]
    report["processes"] = [p for p in workers if p is not None]
    report["outside_approved_affinity"] = [p["pid"] for p in report["processes"]
                                          if not set(p["affinity"]).issubset(CPUS)]
    main = int(state.get("MainPID", "0"))
    controller = next((p for p in report["processes"] if p["pid"] == main), None)
    path = run / "origin.json"
    if controller and path.exists():
        origin = read(path)
        saved = origin["process"]
        report["controller_matches_origin"] = (
            origin["boot_id"] == report["boot_id"] and origin["invocation"] == state["InvocationID"]
            and origin["freeze_sha256"] == pin
            and all(saved[k] == controller[k] for k in ("pid", "start_ticks", "cgroup", "argv")))
    for name in ("progress", "production-stop"):
        if (run / (name + ".json")).is_file():
            report[name] = read(run / (name + ".json"))
    plans = sorted((run / "blocks").glob("*/plan.json"), key=lambda p: p.stat().st_mtime_ns)
    report["block_plans"] = len(plans)
    if plans:
        latest = plans[-1].parent
        plan = read(latest / "plan.json")
        rows = plan.get("slots", plan.get("ids", []))
        keys = [s["id"] if isinstance(s, dict) else s for s in rows]
        receipts = sum((run / "games" / k / "receipt.json").is_file() for k in keys)
        report["latest_block"] = {"path": latest.name, "planned": len(keys), "saved_receipts": receipts,
                                  "done": (latest / "done.json").exists(),
                                  "verified": (latest / "verified.json").exists()}
        report["open_games"] = {}
        for key in keys:
            work = run / "games" / key
            if (work / "progress.json").is_file() and not (work / "receipt.json").exists():
                report["open_games"][key] = read(work / "progress.json")
                journal = work / "moves.jsonl"
                if journal.is_file():
                    report["open_games"][key]["saved_journal_bytes"] = journal.stat().st_size
    return report


def _counter(state):
    if (state.get("MainPID") != "0" or state.get("SubState") not in ("dead", "exited", "failed")
            or state.get("TasksCurrent") not in ("0", "[not set]") or _active_pids(state)
            or state.get("CPUAccounting") != "yes" or state.get("CPUQuotaPerSecUSec") != "4s"
            or state.get("CPUAffinity") != "0-3 6-9" or not state.get("CPUUsageNSec", "").isdigit()
            or not re.fullmatch(r"[a-f0-9]{32}", state.get("InvocationID", ""))):
        raise ValueError("A settled account requires an identified, metered service with no workers")
    start = int(state["ExecMainStartTimestampMonotonic"])
    stop = int(state["ExecMainExitTimestampMonotonic"])
    if not 0 < start <= stop:
        raise ValueError("The service lacks a consistent execution interval")
    return start, stop, int(state["CPUUsageNSec"])


def _service_command(state):
    manager = "org.freedesktop.systemd1"
    query = ["busctl", "--user", "--json=short"]
    path = json.loads(subprocess.check_output(
        [*query, "call", manager, "/org/freedesktop/systemd1", manager + ".Manager", "GetUnit", "s", state["Id"]],
        text=True, timeout=10))["data"][0]
    rows = json.loads(subprocess.check_output(
        [*query, "get-property", manager, path, manager + ".Service", "ExecStart"], text=True, timeout=10))["data"]
    if len(rows) != 1:
        return None
    executable, argv, _, _, start_us, _, exit_us, pid, _, _ = rows[0]
    if (not argv or argv[0] != executable or str(pid) != state["ExecMainPID"] or str(start_us) != state["ExecMainStartTimestampMonotonic"]
            or str(exit_us) != state["ExecMainExitTimestampMonotonic"]):
        return None
    return argv


def _submitted_argv_matches(state, argv):
    return _service_command(state) == argv


def settle(run, pin):
    frozen = _freeze(run, pin)
    request = read(run / "launch-request.json")
    state = unit_fields()
    start, stop, cpu = _counter(state)
    inv = state["InvocationID"]
    boot = clock_identity()["boot_id"]
    clone = Path(request["working_directory"])
    expected_argv = [str(clone / ".cache/venvs/cuda/bin/python"), str(clone / "tools/run_kyu_joint.py"),
                     str(run), "--freeze-sha256", pin]
    if (request.get("argv") != expected_argv or request["freeze_sha256"] != pin or request["source"] != frozen["source"]
            or request["unit"] != UNIT or state["Id"] != UNIT or request["boot_id"] != boot
            or not 0 < request["monotonic_s"] <= start / 1_000_000
            or not _submitted_argv_matches(state, request["argv"])):
        raise ValueError("The stopped service differs from the frozen one-use launch")
    origin = run / "invocations" / (inv + ".json")
    if origin.is_file():
        saved = read(origin)
        if (saved["invocation"] != inv or saved["freeze_sha256"] != pin or saved["boot_id"] != boot
                or saved["process"]["pid"] != int(state["ExecMainPID"])
                or saved["process"]["argv"] != request["argv"]):
            raise ValueError("The saved controller identity differs from the final service")
    receipt = {"freeze_sha256": pin, "service": state, "invocation": inv, "boot_id": boot,
               "source": frozen["source"], "launch_request_sha256": fingerprint(run / "launch-request.json"),
               "cpu_ns": cpu, "gpu_reserved_seconds": (stop - start) / 1e6}
    dest = run / "accounting" / ("service-" + inv + ".json")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        old = read(dest)
        if any(old[k] != receipt[k] for k in receipt if k != "service"):
            raise ValueError("The recorded final service counters or identity changed")
    else:
        create(dest, receipt)
    return {"path": str(dest), "settled": str(dest), "sha256": fingerprint(dest),
            "cpu_ns": cpu, "gpu_reserved_seconds": receipt["gpu_reserved_seconds"]}


def _operation(run, name):
    if not isinstance(name, str) or not re.fullmatch("[a-z0-9][a-z0-9-]{0,70}", name):
        raise ValueError("Expected a short lowercase operation name")
    return run / "operations" / name


def settle_aux(run, name):
    dest = _operation(run, name)
    receipt_path = dest / "receipt.json"
    if receipt_path.exists():
        return read(receipt_path)
    start_record = read(dest / "start.json")
    if start_record["name"] != name or start_record["unit"] != AUX_PREFIX + name + ".service":
        raise ValueError("Auxiliary operation identity differs from its directory")
    state = unit_fields(start_record["unit"])
    begin, end, cpu = _counter(state)
    if (state["Id"] != start_record["unit"] or start_record["boot_id"] != clock_identity()["boot_id"]
            or begin < start_record["monotonic_s"] * 1e6
            or not _submitted_argv_matches(state, start_record["program"])):
        raise ValueError("The auxiliary service does not match its saved request")
    elapsed = (end - begin) / 1e6
    status_code = int(state["ExecMainStatus"])
    exit_code = status_code if state["ExecMainCode"] == "1" else (128 + status_code)
    if state["Result"] != "success" and exit_code == 0:
        exit_code = 1
    receipt = {"name": name, "start_sha256": fingerprint(dest / "start.json"),
               "device": start_record["device"], "unit": state["Id"], "invocation": state["InvocationID"],
               "service": state, "exit": exit_code, "cpu_ns": cpu, "wall_seconds": elapsed,
               "gpu_reserved_seconds": elapsed if start_record["device"] == "gpu" else 0}
    create(receipt_path, receipt)
    return receipt


def run_aux(run, name, device, seconds, command, *, start_utc=START, end_utc=END,
            production_unit=UNIT, cwd=None, environment=None, provenance=None):
    dest = _operation(run, name)
    if device not in ("cpu", "gpu") or not command or sorted(os.sched_getaffinity(0)) != CPUS:
        raise ValueError("Auxiliary work needs a command on the four assigned cores and a device")
    limit = _limit(seconds, end_utc, start=start_utc)
    cwd = ROOT if cwd is None else cwd
    unit = AUX_PREFIX + name + ".service"
    with _admission(run):
        if dest.exists():
            raise FileExistsError(dest)
        _require_absent_unit(unit)
        if device == "gpu":
            if (run / "launch-request.json").exists():
                if not list((run / "accounting").glob("service-*.json")) or _active_pids(unit_fields(production_unit)):
                    raise ValueError("The production GPU reservation is still open")
            _check_no_gpu_job(run)
        program = ["/usr/bin/timeout", "--kill-after=2s", str(limit), *command]
        if device == "gpu":
            program = ["/usr/bin/flock", "--nonblock", str(run / "gpu.lock"), *program]
        dest.mkdir(parents=True, exist_ok=False)
        invoke = _command(unit, cwd, limit + 4, device, program, dest, environment=environment)
        start = {**clock_identity(), "unit": unit, "name": name, "device": device, "command": command,
                 "program": program, "cwd": str(cwd), "limit_seconds": limit,
                 "affinity": CPUS, "systemd_command": invoke}
        if provenance is not None:
            start["provenance"] = provenance
        create(dest / "start.json", start)
        submitted = subprocess.run(invoke, capture_output=True, text=True, timeout=15)
        create(dest / "submission.json", {"returncode": submitted.returncode, "stdout": submitted.stdout,
                                          "stderr": submitted.stderr})
        if submitted.returncode and unit_fields(unit).get("LoadState") == "not-found":
            create(dest / "receipt.json", {"name": name, "start_sha256": fingerprint(dest / "start.json"),
                   "unit": unit, "invocation": None, "device": device, "exit": submitted.returncode,
                   "reason": "systemd rejected the request before execution", "cpu_ns": 0,
                   "gpu_reserved_seconds": 0, "wall_seconds": 0})
            return submitted.returncode
    while time.monotonic() - start["monotonic_s"] <= limit + 20:
        state = unit_fields(unit)
        if state.get("SubState") in ("dead", "exited", "failed") and not _active_pids(state):
            receipt = settle_aux(run, name)
            subprocess.run(["systemctl", "--user", "stop", unit], check=False, capture_output=True, timeout=10)
            return receipt["exit"]
        time.sleep(0.4)
    raise RuntimeError(f"Awaiting final accounting for {unit}. Use settle-aux after all descendants exit.")


def costs(run, pin):
    _freeze(run, pin)
    service_files = list((run / "accounting").glob("service-*.json"))
    if len(service_files) != 1:
        raise ValueError("Cost reporting requires exactly one settled original production service")
    service_file, = service_files
    service = read(service_file)
    if (service["freeze_sha256"] != pin or service["service"]["Id"] != UNIT
            or service["launch_request_sha256"] != fingerprint(run / "launch-request.json")
            or service_file.name != "service-" + service["invocation"] + ".json"):
        raise ValueError("Wrong production accounting")
    human = read(run / "human-preflight/costs-v1.json", HUMAN_COST_PIN)
    deck = run / "operations/deck-v1/time.txt"
    if fingerprint(deck) != DECK_TIME_PIN:
        raise ValueError("The original deck timing receipt differs")
    user, _, system, _, elapsed, _ = deck.read_text().split()
    prep = [{"path": "human-preflight/costs-v1.json", "sha256": HUMAN_COST_PIN,
             "cpu_seconds": human["cpu_seconds"],
             "gpu_reserved_seconds": human["reserved_gpu_seconds_upper_bound"]},
            {"path": "operations/deck-v1/time.txt", "sha256": DECK_TIME_PIN,
             "cpu_seconds": float(user) + float(system), "wall_seconds": float(elapsed),
             "gpu_reserved_seconds": 0}]
    technical_path = "technical-preflight-v1/service-accounting.json"
    technical = read(run / technical_path, TECHNICAL_COST_PIN)
    prep.append({"path": technical_path, "sha256": TECHNICAL_COST_PIN,
                 "cpu_seconds": technical["cpu_ns"] / 1e9, "invocation": technical["invocation_id"],
                 "gpu_reserved_seconds": technical["gpu_reserved_seconds"]})
    invocations = {service["invocation"], technical["invocation_id"]}
    rows = []
    for dest in sorted((run / "operations").iterdir()):
        if dest.name == "deck-v1":
            continue
        receipt = read(dest / "receipt.json")
        if (receipt["name"] != dest.name or receipt["unit"] != AUX_PREFIX + dest.name + ".service"
                or fingerprint(dest / "start.json") != receipt["start_sha256"]
                or receipt["invocation"] is not None and receipt["invocation"] in invocations):
            raise ValueError("Repeated or mismatched auxiliary receipt")
        invocations.add(receipt["invocation"])
        rows.append({"path": str((dest / "receipt.json").relative_to(run)),
                     "sha256": fingerprint(dest / "receipt.json"), "exit": receipt["exit"],
                     "invocation": receipt["invocation"], "cpu_ns": receipt["cpu_ns"],
                     "gpu_reserved_seconds": receipt["gpu_reserved_seconds"]})
    cpu_ns = service["cpu_ns"] + sum(r["cpu_ns"] for r in rows)
    cpu_seconds = cpu_ns / 1e9 + sum(r["cpu_seconds"] for r in prep)
    elapsed_seconds = -remaining(START)
    reserved = service["gpu_reserved_seconds"] + sum(r["gpu_reserved_seconds"] for r in rows)
    return {"schema": "kyu_joint_costs_v1", "freeze_sha256": pin, "as_of_utc": now().isoformat(),
            "cpu_seconds": cpu_seconds,
            "unmetered_local_cpu_seconds_upper_bound": max(0, elapsed_seconds * len(CPUS) - cpu_seconds + 0.02),
            "gpu_reserved_seconds": reserved + sum(r["gpu_reserved_seconds"] for r in prep),
            "elapsed_since_allowance_start_seconds": elapsed_seconds,
            "production": {"path": str(service_file.relative_to(run)), "sha256": fingerprint(service_file),
                           "cpu_ns": service["cpu_ns"], "gpu_reserved_seconds": service["gpu_reserved_seconds"]},
            "preparation": prep, "operations": rows,
            "scope": ("Production and bounded auxiliary cgroups include all descendants and failed jobs. "
                      "GPU seconds measure reserved wall time, including startup. Initial deck CPU is recorded "
                      "to 0.01 seconds. Routine source editing, short inspections, and remote model review have "
                      "no per-command CPU meter. The loose upper bound for unmetered local CPU assumes all eight "
                      "logical CPUs on the four permitted cores were busy for the entire elapsed interval, "
                      "subtracts metered CPU, and allows for deck-timer rounding.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for key in ("launch", "status", "settle", "costs"):
        sub = subs.add_parser(key)
        sub.add_argument("run", type=Path)
        sub.add_argument("--freeze-sha256", required=True)
        if key == "costs":
            sub.add_argument("--output", type=Path)
    sub = subs.add_parser("aux")
    sub.add_argument("run", type=Path)
    sub.add_argument("name")
    sub.add_argument("device", choices=("cpu", "gpu"))
    sub.add_argument("seconds", type=int)
    sub.add_argument("command", nargs=argparse.REMAINDER)
    sub = subs.add_parser("settle-aux")
    sub.add_argument("run", type=Path)
    sub.add_argument("name")
    args = parser.parse_args()
    run = args.run.resolve()
    if run != (ROOT / "runs" / STUDY).resolve():
        parser.error("The output must be the original joint calibration run")
    if args.action == "aux":
        return run_aux(run, args.name, args.device, args.seconds, args.command)
    if args.action == "settle-aux":
        result = settle_aux(run, args.name)
    else:
        result = {"launch": launch, "status": status, "settle": settle, "costs": costs}[args.action](
            run, args.freeze_sha256)
    if getattr(args, "output", None):
        if not args.output.resolve().is_relative_to(run):
            parser.error("A saved cost snapshot must be inside the original run")
        create(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
