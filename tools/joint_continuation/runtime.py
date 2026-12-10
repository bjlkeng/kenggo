"""Launch and account for the one additional service on the original study clock."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
from importlib import util
import json
import os
from pathlib import Path
import re
import subprocess

from kyu_cross_rank_runtime import CPUS, GPU, clock_identity, create, fingerprint, process_identity, read, remaining

SOURCE = Path(__file__).resolve().parents[2]
ORIGINAL = Path("/home/bojji/.cache/kenggo-e4-joint-calibration-20261206-b828951")
ORIGINAL_SOURCE = {"commit": "b828951514599b11496f89e60bb6d7c270149dfd",
                   "tree": "91695d22a522bbe9b14f4024f59c636d3a5b9d58"}
FREEZE = "8a40057aacf99b1c91320d50b6e49ece2850d77636dca45991ed641b286503c1"
OLD_INVOCATION = "af56fe68a3b14e8d998ac1e1e6385e69"
OLD_COSTS = "publication/costs-delivery-v1.json"
OLD_COSTS_PIN = "aac11a54cbda0f0dedea6540adf8307e632fceedace7a23e04dbdd9b4030a773"
FAILED_UNIT = "kenggo-e4-joint-remainder-20261207.service"
FAILED_INVOCATION = "79295418f8444f7985369deaa0de435f"
FAILED_ACCOUNT = f"accounting/service-{FAILED_INVOCATION}.json"
FAILED_ACCOUNT_PIN = "2b3a4aaa52a3083034f2d834c9a645b3b2738bfbca176ac0aa822336a40c3e6a"
UNIT = "kenggo-e4-joint-remainder-20261207-v2.service"
REQUEST = "launch-request-v2.json"
SUBMISSION = "launch-submission-v2.json"
RUN_NAME = "e4-joint-calibration-2026-12-07-continuation"
PRODUCTION_FILES = (REQUEST, SUBMISSION, "origin.json", "games", "blocks",
                    "invocations", "schedules", "progress.json", "production-stop.json", "selection.json",
                    "confirmation-budget.json", "gpu-observations.jsonl", "gpu-preflight.json")

# The old game tree predates the argv-boundary fix for systemd accounting.
_spec = util.spec_from_file_location("joint_service_accounting", SOURCE / "tools/kyu_joint_runtime.py")
systemd = util.module_from_spec(_spec)
_spec.loader.exec_module(systemd)


def _study(parent, run, pin):
    if (pin != FREEZE or parent != (ORIGINAL / "runs" / systemd.STUDY).resolve()
            or run != parent.parent / RUN_NAME or run.resolve() != run):
        raise ValueError("Expected the original calibration and its separate continuation directory")
    frozen = systemd._freeze(parent, pin)
    read(run / "freeze.json", pin)
    remainder = read(run / "remainder.json")
    if (frozen["source"] != ORIGINAL_SOURCE or remainder.get("schema") != "kyu_joint_remainder_v1"
            or remainder.get("freeze_sha256") != pin or remainder.get("parent_invocation") != OLD_INVOCATION):
        raise ValueError("The remainder belongs to a different original study")
    return frozen


def _check_remainder(parent, run, pin):
    if __package__:
        from .evidence import baseline
    else:
        from evidence import baseline
    baseline(parent, run, pin)


def _original_account(parent):
    book = read(parent / OLD_COSTS, OLD_COSTS_PIN)
    production = book["production"]
    receipt = read(parent / production["path"], production["sha256"])
    current = systemd.unit_fields(systemd.UNIT)
    start, stop, cpu = systemd._counter(current)
    saved = receipt["service"]
    if (current["Id"] != systemd.UNIT or current["InvocationID"] != OLD_INVOCATION
            or receipt["invocation"] != OLD_INVOCATION or receipt["boot_id"] != clock_identity()["boot_id"]
            or any(current.get(k) != saved.get(k) for k in ("ExecMainPID", "ExecMainStartTimestampMonotonic",
                     "ExecMainExitTimestampMonotonic", "ExecMainStatus", "ExecMainCode", "Result", "NRestarts"))
            or cpu != production["cpu_ns"] or (stop-start)/1e6 != production["gpu_reserved_seconds"]):
        raise ValueError("The original systemd service differs from its immutable final receipt")
    return book, receipt


def _original_operations(parent, book):
    paths = {parent / r["path"]: r["sha256"] for r in book["operations"]}
    folders = {p.parent for p in paths} | {parent / "operations/deck-v1"}
    if set((parent / "operations").iterdir()) != folders:
        raise ValueError("Original operations differ from the sealed cost ledger")
    for path, pin in paths.items():
        receipt = read(path, pin)
        if fingerprint(path.with_name("start.json")) != receipt["start_sha256"]:
            raise ValueError("An original auxiliary operation changed")


def _checkout(directory, commit):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(directory), *args],
                                       text=True, timeout=30).strip()

    if (not re.fullmatch("[a-f0-9]{40}", commit) or git("rev-parse", "--show-toplevel") != str(directory)
            or git("status", "--porcelain", "--untracked-files=all") or git("rev-parse", "HEAD") != commit):
        raise ValueError(f"Expected a clean checkout at the pinned revision: {directory}")
    return {"commit": commit, "tree": git("rev-parse", "HEAD^{tree}")}


def _check_inputs(parent, frozen):
    refs = read(ORIGINAL / frozen["old_inputs"]["path"], frozen["old_inputs"]["sha256"])["freeze"]["inputs"]
    expected = {ORIGINAL / ref["path"]: ref["sha256"] for ref in (*refs.values(), frozen["old_results"])}
    expected.update({ORIGINAL / path: pin for path, pin in frozen["human_inputs"]["files"].items()})
    expected.update({ORIGINAL / "configs/e4_joint_calibration_v1.json": frozen["config_sha256"],
                     ORIGINAL / "plan/e4_joint_calibration_v1.md": frozen["plan_sha256"],
                     parent / "deck.json": frozen["deck_sha256"],
                     ORIGINAL / ".cache/katago-reference-komi-study/katago-reference":
                     "8fbf445e1772a62a0b5899fff92ad9e665e0a8090e64734094c21c5c74dd8e86",
                     ORIGINAL / ".cache/venvs/cuda/bin/python":
                     "202c17d1671602a4ef1d43e9b2fdbef0769443f37bf5e51f6b603e0b2c27d9d8"})
    for path, pin in expected.items():
        if fingerprint(path) != pin:
            raise ValueError(f"Frozen input changed: {path}")


def _source(directory, parent, commit):
    if directory in (ORIGINAL, parent.parents[1]) or directory.resolve() != directory:
        raise ValueError("Use the separate continuation checkout")
    if _checkout(ORIGINAL, ORIGINAL_SOURCE["commit"]) != ORIGINAL_SOURCE:
        raise ValueError("The original game tree changed")
    source = _checkout(directory, commit)
    for name in ("run.py", "runtime.py", "evidence.py"):
        path = directory / "tools/joint_continuation" / name
        subprocess.run(["git", "-C", str(directory), "ls-files", "--error-unmatch", "--", str(path)],
                       check=True, capture_output=True, timeout=10)
        if not path.is_file() or path.resolve() != path:
            raise ValueError("The continuation script is outside its reviewed checkout")
    return source


def _argv(parent, run, pin, directory):
    return [str(ORIGINAL / ".cache/venvs/cuda/bin/python"), str(directory / "tools/joint_continuation/run.py"),
            str(parent), str(run), "--freeze-sha256", pin]


def _environment(parent, device):
    _, receipt = _original_account(parent)
    request = read(parent / "launch-request.json", receipt["launch_request_sha256"])
    return {**request["environment"], "PYTHONPATH": os.pathsep.join(map(str, (ORIGINAL / "tools", ORIGINAL / "src"))),
            "CUDA_VISIBLE_DEVICES": "0" if device == "gpu" else "", "WANDB_MODE": "disabled"}


def _command(limit, environment, argv):
    base = systemd._command(UNIT, ORIGINAL, limit, "gpu", argv)
    return [*[s for s in base[:-len(argv)] if not s.startswith("--setenv=")],
            *["--setenv=" + key + "=" + value for key, value in environment.items()], *argv]


@contextmanager
def production_locks(parent):
    with (parent.parent / ".kenggo-gpu.lock").open("a") as common, (parent / "gpu.lock").open("rb") as old:
        for lock in (common, old):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def gpu_snapshot():
    def query(kind, fields):
        return subprocess.check_output(["nvidia-smi", "--id=0", f"--query-{kind}={fields}",
                                        "--format=csv,noheader,nounits"], text=True, timeout=10).strip()

    device, uuid = [value.strip() for value in query("gpu", "name,uuid").split(",")]
    if device != GPU or not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
        raise ValueError("The target device is not the original RTX 3090")
    pids = set()
    for row in query("compute-apps", "gpu_uuid,pid").splitlines():
        actual_uuid, pid = [value.strip() for value in row.split(",")]
        if actual_uuid != uuid or not pid.isdecimal() or int(pid) < 1:
            raise ValueError("Unexpected device or compute process in the target GPU query")
        pids.add(int(pid))
    return {"device": device, "uuid": uuid, "compute_pids": sorted(pids)}


def _gpu_idle():
    gpu = gpu_snapshot()
    if gpu["compute_pids"]:
        raise ValueError(f"The target GPU has active compute processes: {gpu['compute_pids']}")
    return gpu


def _failed_startup(run):
    saved = read(run / FAILED_ACCOUNT, FAILED_ACCOUNT_PIN)
    request = read(run / "launch-request.json", saved["launch_request_sha256"])
    submission = read(run / "launch-submission.json", "f2c3443d9c78aeb2c33947635e7fe1006be767e799513e4a3039992e90df6d4b")
    state = systemd.unit_fields(FAILED_UNIT)
    start, end, cpu = systemd._counter(state)
    if (state["Id"] != FAILED_UNIT or state["InvocationID"] != FAILED_INVOCATION
            or saved["invocation"] != FAILED_INVOCATION or saved["freeze_sha256"] != FREEZE
            or saved["boot_id"] != clock_identity()["boot_id"] or saved["remainder_sha256"] != fingerprint(run / "remainder.json")
            or request["unit"] != FAILED_UNIT or submission["returncode"] != 0
            or any(state[k] != saved["service"][k] for k in ("ExecMainPID", "ExecMainStartTimestampMonotonic",
                   "ExecMainExitTimestampMonotonic", "ExecMainStatus", "ExecMainCode", "Result", "NRestarts"))
            or cpu != saved["cpu_ns"] or (end - start) / 1e6 != saved["gpu_reserved_seconds"]):
        raise ValueError("The stopped pre-game service differs from its pinned accounting")
    return {"path": FAILED_ACCOUNT, "sha256": FAILED_ACCOUNT_PIN,
            **{k: saved[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds")}}


def _require_new_run(run):
    _failed_startup(run)
    if set((run / "accounting").iterdir()) != {run / FAILED_ACCOUNT}:
        raise ValueError("Only the settled pre-game attempt may precede this launch")
    if any(os.path.lexists(run / name) for name in PRODUCTION_FILES):
        raise FileExistsError("The continuation already has a launch request or production evidence")


def launch(parent, run, pin, source_commit):
    frozen = _study(parent, run, pin)
    if sorted(os.sched_getaffinity(0)) != CPUS:
        raise ValueError("Launch requires the original four physical cores")
    with systemd._admission(run):
        _require_new_run(run)
        systemd._require_absent_unit(UNIT)
        source = _source(SOURCE, parent, source_commit)
        _check_inputs(parent, frozen)
        _check_remainder(parent, run, pin)
        environment = _environment(parent, "gpu")
        systemd._check_no_gpu_job(run)
        _original_operations(parent, _original_account(parent)[0])
        with production_locks(parent):
            gpu = _gpu_idle()
        limit = systemd._limit(72 * 3600, systemd.GAME_END)
        argv = _argv(parent, run, pin, SOURCE)
        command = _command(limit, environment, argv)
        request = {**clock_identity(), "unit": UNIT, "argv": argv, "freeze_sha256": pin,
                   "remainder_sha256": fingerprint(run / "remainder.json"), "failed_startup_sha256": FAILED_ACCOUNT_PIN,
                   "source": frozen["source"],
                   "continuation_source": source, "continuation_checkout": str(SOURCE),
                   "working_directory": str(ORIGINAL), "environment": environment, "gpu_before_launch": gpu,
                   "systemd_command": command, "limit_seconds": limit}
        create(run / REQUEST, request)
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        create(run / SUBMISSION, {**clock_identity(), "returncode": result.returncode,
                                                "stdout": result.stdout, "stderr": result.stderr})
        result.check_returncode()
    return request


def _request(parent, run, pin):
    frozen = _study(parent, run, pin)
    req = read(run / REQUEST)
    directory = Path(req["continuation_checkout"])
    source = _source(directory, parent, req["continuation_source"]["commit"])
    argv = _argv(parent, run, pin, directory)
    environment = _environment(parent, "gpu")
    limit = req["limit_seconds"]
    authorized = datetime.fromisoformat(systemd.GAME_END) - datetime.fromisoformat(req["utc"])
    if (req["freeze_sha256"] != pin or req["source"] != frozen["source"] or req["unit"] != UNIT
            or req["continuation_source"] != source or req["working_directory"] != str(ORIGINAL)
            or req["failed_startup_sha256"] != _failed_startup(run)["sha256"]
            or req["remainder_sha256"] != fingerprint(run / "remainder.json")
            or req["boot_id"] != clock_identity()["boot_id"] or req["argv"] != argv
            or req["environment"] != environment or req["systemd_command"] != _command(limit, environment, argv)
            or type(limit) is not int or not 0 < limit <= authorized.total_seconds()):
        raise ValueError("The request differs from the authorized continuation service")
    return req


def _unit(unit=UNIT):
    state = systemd.unit_fields(unit)
    if state.get("LoadState") != "not-found":
        extra = subprocess.check_output(["systemctl", "--user", "show", unit, "-pType", "-pSlice",
                                         "-pWorkingDirectory", "-pRestrictAddressFamilies"], text=True, timeout=10)
        state.update(line.split("=", 1) for line in extra.splitlines() if "=" in line)
    return state


def _duration(text):
    fields = {"d": 86400, "h": 3600, "min": 60, "s": 1}
    if not re.fullmatch(r"\d+(?:d|h|min|s)(?: \d+(?:d|h|min|s))*", text):
        raise ValueError("Expected an integral systemd runtime limit")
    return sum(int(value) * fields[unit] for value, unit in re.findall(r"(\d+)(d|h|min|s)", text))


def _properties(state, req, *, unit=UNIT, excluded_invocations=(OLD_INVOCATION, FAILED_INVOCATION)):
    expected = {"Id": unit, "CPUAccounting": "yes", "CPUQuotaPerSecUSec": "4s", "CPUAffinity": "0-3 6-9",
                "Restart": "no", "NRestarts": "0", "RemainAfterExit": "yes", "KillMode": "control-group",
                "TimeoutStopUSec": "3s", "Type": "exec", "Slice": "app.slice", "WorkingDirectory": str(ORIGINAL)}
    wrong = [k for k, v in expected.items() if state.get(k) != v]
    if (wrong or _duration(state.get("RuntimeMaxUSec", "")) != req["limit_seconds"]
            or set(state.get("RestrictAddressFamilies", "").split()) != {"AF_NETLINK", "AF_UNIX"}
            or state.get("InvocationID") in excluded_invocations
            or not re.fullmatch("[a-f0-9]{32}", state.get("InvocationID", ""))
            or not 0 < req["monotonic_s"] <= int(state["ExecMainStartTimestampMonotonic"]) / 1e6):
        raise ValueError(f"The unit properties differ from the launch: {wrong or 'clock, invocation or address families'}")
    if state.get("MainPID", "0") != "0":
        # Type=exec reports distinct launch and main-process clocks while its process is alive.
        proc = process_identity(int(state["MainPID"]))
        matches = (state["MainPID"] == state["ExecMainPID"] and proc is not None
                   and proc["cgroup"] == state["ControlGroup"] and proc["argv"] == req["argv"])
    else:
        matches = systemd._submitted_argv_matches(state, req["argv"])
    if not matches:
        raise ValueError("The service process or its exact argv differs from the launch")


def _running_controller(run, req, state, *, unit, deadline, checkout, production_files):
    actual_start = int(state["ExecMainStartTimestampMonotonic"]) / 1e6
    authorized = (datetime.fromisoformat(deadline) - datetime.fromisoformat(req["utc"])).total_seconds()
    if (actual_start - req["monotonic_s"] + req["limit_seconds"] + 3 > authorized
            or any(os.path.lexists(run / name) for name in production_files if not name.startswith("launch-"))):
        raise ValueError("The continuation launch is late or already has production evidence")
    process = process_identity(os.getpid())
    invocation = os.environ.get("INVOCATION_ID")
    if (state.get("MainPID") != str(os.getpid()) or invocation != state["InvocationID"] or not process
            or process["affinity"] != CPUS or process["argv"] != req["argv"]
            or process["cgroup"] != state["ControlGroup"] or Path(process["cgroup"]).name != unit
            or Path.cwd() != ORIGINAL or str(SOURCE) != checkout
            or any(os.environ.get(k) != v for k, v in req["environment"].items())
            or remaining(deadline) <= 20):
        raise ValueError("The controller process, clock, cgroup, working directory or environment differs")
    for module, expected in (("kenggo", ORIGINAL / "src/kenggo/__init__.py"),
                             *((name, ORIGINAL / "tools" / (name + ".py")) for name in
                               ("kyu_joint_game", "kyu_joint_schedule", "kyu_joint_evidence", "kyu_gpu_move_probe",
                                "kyu_gpu_engine", "kyu_gpu_batch", "kyu_joint_human", "kyu_cross_rank_game",
                                "kyu_joint_statistics", "run_kyu_joint"))):
        spec = util.find_spec(module)
        if spec is None or Path(spec.origin).resolve() != expected:
            raise ValueError(f"The game module comes from a different checkout: {module}")
    gpu = _gpu_idle()
    if gpu != req["gpu_before_launch"]:
        raise ValueError("The target device changed between submission and service startup")
    return process, invocation, gpu


def service_origin(parent, run, pin):
    """Attest the running controller before it opens a game or consumes GPU work."""
    req = _request(parent, run, pin)
    state = _unit()
    _properties(state, req)
    _check_inputs(parent, read(run / "freeze.json", pin))
    process, invocation, gpu = _running_controller(run, req, state, unit=UNIT, deadline=systemd.GAME_END,
        checkout=req["continuation_checkout"], production_files=PRODUCTION_FILES)
    return {**clock_identity(), "freeze_sha256": pin, "invocation": invocation, "process": process,
            "launch_request_sha256": fingerprint(run / REQUEST), "remainder_sha256": req["remainder_sha256"],
            "source": req["source"], "continuation_source": req["continuation_source"], "systemd": state,
            "working_directory": str(Path.cwd()), "gpu_before_work": gpu}


def _settled(parent, run, pin):
    req = _request(parent, run, pin)
    state = _unit()
    start, stop, cpu = systemd._counter(state)
    _properties(state, req)
    invocation = state["InvocationID"]
    launch_pin = fingerprint(run / REQUEST)
    path = run / "origin.json"
    if path.exists():
        origin = read(path)
        if (origin["invocation"] != invocation or origin["boot_id"] != req["boot_id"]
                or origin["freeze_sha256"] != pin or origin["launch_request_sha256"] != launch_pin
                or origin["remainder_sha256"] != req["remainder_sha256"]
                or origin["continuation_source"] != req["continuation_source"] or origin["source"] != req["source"]
                or origin["process"]["pid"] != int(state["ExecMainPID"]) or origin["process"]["argv"] != req["argv"]
                or Path(origin["process"]["cgroup"]).name != UNIT or origin["process"]["affinity"] != CPUS):
            raise ValueError("The stopped continuation differs from its saved controller identity")
    elif any(any((run / name).glob("*")) for name in ("games", "blocks", "schedules", "invocations")):
        raise ValueError("Production files exist without an attested continuation controller")
    return {"service": state, "freeze_sha256": pin, "invocation": invocation, "boot_id": req["boot_id"],
            "source": req["source"], "continuation_source": req["continuation_source"],
            "launch_request_sha256": launch_pin, "remainder_sha256": req["remainder_sha256"],
            "cpu_ns": cpu, "gpu_reserved_seconds": (stop-start)/1e6}


def _account_file(run, receipt):
    return run / "accounting" / ("service-" + receipt["invocation"] + ".json")


def settled_receipt(parent, run, pin):
    receipt = _settled(parent, run, pin)
    path = _account_file(run, receipt)
    if set(path.parent.iterdir()) != {run / FAILED_ACCOUNT, path}:
        raise ValueError("Expected the pre-game and game service receipts")
    saved = read(path)
    stable = set(receipt["service"]) - {"TasksCurrent", "ControlGroup"}
    if (any(saved.get(k) != v for k, v in receipt.items() if k != "service")
            or any(saved["service"].get(k) != receipt["service"][k] for k in stable)):
        raise ValueError("The saved final continuation accounting differs from the retained unit")
    return saved


def settle(parent, run, pin):
    receipt = _settled(parent, run, pin)
    path = _account_file(run, receipt)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        create(path, receipt)
    settled_receipt(parent, run, pin)
    return {"path": str(path), "sha256": fingerprint(path), "invocation": receipt["invocation"],
            "cpu_ns": receipt["cpu_ns"], "gpu_reserved_seconds": receipt["gpu_reserved_seconds"]}


def status(parent, run, pin):
    _study(parent, run, pin)
    return _status(run, pin, _unit(), REQUEST)


def _status(run, pin, state, request_name):
    pids = systemd._active_pids(state)
    group = state.get("ControlGroup")
    processes = [p for pid in pids if (p := process_identity(pid)) and group
                 and (p["cgroup"] == group or p["cgroup"].startswith(group + "/"))]
    report = {**clock_identity(), "freeze_sha256": pin, "service": state, "service_pids": pids,
              "processes": processes, "outside_approved_affinity": [p["pid"] for p in processes
                                                                    if not set(p["affinity"]) <= set(CPUS)]}
    main = next((p for p in processes if str(p["pid"]) == state.get("MainPID")), None)
    if main and (run / "origin.json").is_file():
        origin = read(run / "origin.json")
        report["controller_matches_origin"] = (origin["invocation"] == state["InvocationID"]
            and origin["boot_id"] == report["boot_id"] and origin["freeze_sha256"] == pin
            and origin["launch_request_sha256"] == fingerprint(run / request_name)
            and all(origin["process"][k] == main[k] for k in ("pid", "start_ticks", "cgroup", "argv", "affinity")))
    for name in ("progress", "production-stop"):
        if (run / (name + ".json")).exists():
            report[name] = read(run / (name + ".json"))
    try:
        gpu = gpu_snapshot()
        report["gpu"] = gpu
        members = set(systemd._active_pids(state))
        report["gpu_pids_outside_continuation"] = sorted(set(gpu["compute_pids"]) - members)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report["gpu_query_error"] = str(exc)
    return report


def run_aux(parent, run, pin, name, device, seconds, argv):
    _study(parent, run, pin)
    environment = _environment(parent, device)
    command = ["/usr/bin/env", *[k + "=" + v for k, v in environment.items()], *argv]
    if not argv:
        raise ValueError("An auxiliary command is required")
    if device == "gpu":
        state = systemd.unit_fields(UNIT)
        if state.get("LoadState") != "not-found":
            settled_receipt(parent, run, pin)
        with production_locks(parent):
            _gpu_idle()
        command = ["/usr/bin/flock", "--nonblock", str(parent.parent / ".kenggo-gpu.lock"),
                   "/usr/bin/flock", "--nonblock", str(parent / "gpu.lock"), *command]
    return systemd.run_aux(run, "remainder-" + name, device, seconds, command)


def _operation_receipts(run, used, prefix):
    operations = []
    for dest in sorted((run / "operations").glob("*")):
        start = read(dest / "start.json")
        path_aux = dest / "receipt.json"
        aux = read(path_aux)
        if (not dest.name.startswith(prefix) or dest.name != start["name"] or dest.name != aux["name"]
                or not aux["unit"] == start["unit"] == systemd.AUX_PREFIX + dest.name + ".service"
                or fingerprint(dest / "start.json") != aux["start_sha256"] or aux["device"] != start["device"]):
            raise ValueError("Unexpected continuation auxiliary receipt or start record")
        inv = aux["invocation"]
        if inv is None:
            if (aux["exit"] == 0 or aux["cpu_ns"] != 0 or aux["gpu_reserved_seconds"] != 0 or aux["wall_seconds"] != 0
                    or read(dest / "submission.json")["returncode"] != aux["exit"]):
                raise ValueError("Invalid accounting for a rejected auxiliary submission")
        else:
            state = aux["service"]
            start_us, end_us, cpu = systemd._counter(state)
            elapsed = (end_us-start_us)/1e6
            if (inv in used or inv != state["InvocationID"] or state["Id"] != aux["unit"]
                    or aux["cpu_ns"] != cpu or aux["wall_seconds"] != elapsed
                    or aux["gpu_reserved_seconds"] != (elapsed if aux["device"] == "gpu" else 0)):
                raise ValueError("Repeated or inconsistent auxiliary service accounting")
            used.add(inv)
        operations.append({"path": str(path_aux.relative_to(run)), "sha256": fingerprint(path_aux),
                           **{key: aux[key] for key in ("exit", "invocation", "cpu_ns", "gpu_reserved_seconds")}})
    return operations


def costs(parent, run, pin):
    receipt = settled_receipt(parent, run, pin)
    path = _account_file(run, receipt)
    book, old_service = _original_account(parent)
    used = {old_service["invocation"], *(r.get("invocation") for r in book["preparation"] + book["operations"])}
    used.discard(None)
    failed = _failed_startup(run)
    if failed["invocation"] in used or receipt["invocation"] in used | {failed["invocation"]}:
        raise ValueError("Repeated production invocation")
    used.update((failed["invocation"], receipt["invocation"]))
    operations = _operation_receipts(run, used, "remainder-")
    new_services = [failed, receipt, *operations]
    cpu = book["cpu_seconds"] + sum(r["cpu_ns"] for r in new_services) / 1e9
    gpu = book["gpu_reserved_seconds"] + sum(r["gpu_reserved_seconds"] for r in new_services)
    elapsed = -remaining(systemd.START)
    return {"schema": "kyu_joint_continuation_costs_v1", "freeze_sha256": pin, "as_of_utc": clock_identity()["utc"],
            "cpu_seconds": cpu, "gpu_reserved_seconds": gpu, "elapsed_since_allowance_start_seconds": elapsed,
            "unmetered_local_cpu_seconds_upper_bound": max(0, min(72 * 3600, elapsed) * len(CPUS) - cpu + 0.02),
            "original": {"path": OLD_COSTS, "sha256": OLD_COSTS_PIN, "cpu_seconds": book["cpu_seconds"],
                         "gpu_reserved_seconds": book["gpu_reserved_seconds"]},
            "failed_startup": failed, "production": {"path": str(path.relative_to(run)), "sha256": fingerprint(path),
                           **{k: receipt[k] for k in ("cpu_ns", "gpu_reserved_seconds", "invocation")}},
            "operations": operations, "scope": ("The original delivery snapshot includes its failed jobs and preparation. "
                "The continuation uses whole-service CPU and GPU reservation time, including failed operations. "
                "The unmetered CPU upper bound allows eight logical CPUs on the four assigned cores "
                "through the original wall deadline, less metered CPU, plus deck timing precision.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("launch", "status", "settle", "costs", "aux", "settle-aux"):
        sub = actions.add_parser(action)
        sub.add_argument("parent", type=Path)
        sub.add_argument("run", type=Path)
        sub.add_argument("--freeze-sha256", required=True)
        if action == "launch":
            sub.add_argument("--source-commit", required=True)
        if action == "costs":
            sub.add_argument("--output", type=Path)
        if action in ("aux", "settle-aux"):
            sub.add_argument("name")
        if action == "aux":
            sub.add_argument("device", choices=("cpu", "gpu"))
            sub.add_argument("seconds", type=int)
            sub.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    parent, run, pin = args.parent.resolve(), args.run.resolve(), args.freeze_sha256
    if args.action == "aux":
        return run_aux(parent, run, pin, args.name, args.device, args.seconds, args.command)
    if args.action == "settle-aux":
        _study(parent, run, pin)
        result = systemd.settle_aux(run, "remainder-" + args.name)
    elif args.action == "launch":
        result = launch(parent, run, pin, args.source_commit)
    else:
        result = {"status": status, "settle": settle, "costs": costs}[args.action](parent, run, pin)
    if getattr(args, "output", None):
        target = args.output.resolve()
        if not target.is_relative_to(run):
            parser.error("Save the new cost snapshot inside the continuation run")
        create(target, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
