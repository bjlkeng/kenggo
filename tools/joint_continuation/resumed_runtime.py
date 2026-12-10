"""Run the frozen joint calibration within the December 10 allowance."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, read, remaining

if __package__:
    from . import runtime as prior
else:
    import runtime as prior


systemd = prior.systemd
production_locks = prior.production_locks
SOURCE = prior.SOURCE
ORIGINAL = prior.ORIGINAL
FREEZE = prior.FREEZE
PREVIOUS_CHECKOUT = Path("/home/bojji/.cache/kenggo-e4-joint-remainder-20261207-ba7a6df")
PREVIOUS_SOURCE = {"commit": "ba7a6dff22cf2ed9fc1ced3759f25ccb64e0fb2e",
                   "tree": "a85069bb9b46a0effd544b1d9d77976e8a50e6c7"}
PREVIOUS_COSTS = "owner-stop-costs-v1.json"
PREVIOUS_COSTS_PIN = "302cd8d9cc88bac3750cb9c23d2184c04cc8af801e2f66142e00074320baa9f5"
PREVIOUS_INVOCATION = "26662d7e150b475cb2d36adf3c30912a"
PREVIOUS_ACCOUNT = f"accounting/service-{PREVIOUS_INVOCATION}.json"
PREVIOUS_ACCOUNT_PIN = "71f7b1ed64fb816d676b699de7921d8aac5d2b1050fa9bb138fa7406115f0497"
PREVIOUS_STOP = "owner-stop-before-20261207T183652564059Z.json"
PREVIOUS_STOP_PIN = "8ef058be553f6ec7b8304d656a0c867e73e3dae18de1a82cf376e567533662bc"
START = "2026-12-10T21:37:00Z"
GAME_END = "2026-12-12T15:37:00Z"
END = "2026-12-12T21:37:00Z"
WINDOW_FILE = "manifests/e4_joint_calibration_resume_window_v1.json"
RUN_NAME = "e4-joint-calibration-2026-12-10-resume"
UNIT = "kenggo-e4-joint-resume-20261210.service"
REQUEST = "launch-request.json"
SUBMISSION = "launch-submission.json"
AUX = "resume-"
PRODUCTION_FILES = (REQUEST, SUBMISSION, "accounting", *prior.PRODUCTION_FILES[2:])
OLD_INVOCATIONS = (prior.OLD_INVOCATION, prior.FAILED_INVOCATION, PREVIOUS_INVOCATION)


def _local(directory, relative):
    relative = Path(relative)
    path = directory / relative
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or path.resolve() != path:
        raise ValueError(f"Expected a local path inside {directory}: {relative}")
    return path


def _study(parent, previous, run, pin, *, prepared=True):
    if (pin != FREEZE or parent != (ORIGINAL / "runs" / systemd.STUDY).resolve()
            or previous != _local(parent.parent, prior.RUN_NAME) or run != _local(parent.parent, RUN_NAME)):
        raise ValueError("Expected the original run, stopped continuation and December 10 run")
    frozen = systemd._freeze(parent, pin)
    read(_local(previous, "freeze.json"), pin)
    read(_local(run, "freeze.json"), pin)
    window_pin = fingerprint(SOURCE / WINDOW_FILE)
    window = read(_local(run, "window.json"), window_pin)
    dates = [window[k] for k in ("start_utc", "game_cutoff_utc", "end_utc")]
    if (dates != [START, GAME_END, END] or window["freeze_sha256"] != pin
            or window["previous_costs_sha256"] != PREVIOUS_COSTS_PIN or frozen["source"] != prior.ORIGINAL_SOURCE):
        raise ValueError("The local window or frozen source differs from the authorized study")
    if prepared:
        remainder = read(_local(run, "remainder.json"))
        if remainder["freeze_sha256"] != pin:
            raise ValueError("The registered remainder belongs to a different study")
    for name in ("operations", "accounting", "admission.lock", "gpu.lock", REQUEST, SUBMISSION):
        _local(run, name)
    return {"freeze_sha256": pin, "window_sha256": window_pin, "previous_costs_sha256": PREVIOUS_COSTS_PIN,
            "previous_account_sha256": PREVIOUS_ACCOUNT_PIN}


def _closed(unit, archived):
    state = systemd.unit_fields(unit)
    if (state.get("Id") != unit or systemd._active_pids(state)
            or state.get("LoadState") == "not-found" and state.get("InvocationID")):
        raise ValueError(f"Earlier service still has a reservation: {unit}")
    if state.get("LoadState") == "not-found":
        return
    begin, end, cpu = systemd._counter(state)
    saved = archived["service"]
    keys = ("Id", "InvocationID", "ExecMainPID", "ExecMainStartTimestampMonotonic",
            "ExecMainExitTimestampMonotonic", "ExecMainStatus", "ExecMainCode", "Result", "NRestarts")
    if (any(state[key] != saved[key] for key in keys) or cpu != archived["cpu_ns"]
            or (end - begin) / 1e6 != archived["gpu_reserved_seconds"]
            or clock_identity()["boot_id"] != archived["boot_id"]):
        raise ValueError(f"Earlier service differs from its final accounting: {unit}")


def _sealed_operations(directory, rows, extras=()):
    folders = set(extras)
    for row in rows:
        path = _local(directory, row["path"])
        receipt = read(path, row["sha256"])
        if (path.parent.parent != directory / "operations" or path.name != "receipt.json"
                or path.parent.name != receipt["name"] or receipt["invocation"] != row["invocation"]
                or fingerprint(_local(directory, path.relative_to(directory).with_name("start.json")))
                != receipt["start_sha256"] or systemd._active_pids({"Id": receipt["unit"]})):
            raise ValueError(f"Earlier operation changed or still has workers: {path}")
        folders.add(path.parent.name)
    if {p.name for p in _local(directory, "operations").iterdir()} != folders:
        raise ValueError(f"Earlier operations differ from the sealed cost ledger: {directory}")


def _archives(parent, previous):
    original = read(_local(parent, prior.OLD_COSTS), prior.OLD_COSTS_PIN)
    stopped = read(_local(previous, PREVIOUS_COSTS), PREVIOUS_COSTS_PIN)
    account = read(_local(previous, PREVIOUS_ACCOUNT), PREVIOUS_ACCOUNT_PIN)
    read(_local(previous, PREVIOUS_STOP), PREVIOUS_STOP_PIN)
    old = original["production"]
    old_service = read(_local(parent, old["path"]), old["sha256"])
    failed = read(_local(previous, prior.FAILED_ACCOUNT), prior.FAILED_ACCOUNT_PIN)
    if (original["freeze_sha256"] != FREEZE or stopped["freeze_sha256"] != FREEZE
            or stopped["original"] != _book_ref(prior.OLD_COSTS, prior.OLD_COSTS_PIN, original)
            or stopped["production"]["path"] != PREVIOUS_ACCOUNT
            or stopped["production"]["sha256"] != PREVIOUS_ACCOUNT_PIN
            or stopped["failed_startup"]["sha256"] != prior.FAILED_ACCOUNT_PIN
            or account["continuation_source"] != PREVIOUS_SOURCE or account["source"] != prior.ORIGINAL_SOURCE
            or (old_service["invocation"], failed["invocation"], account["invocation"]) != OLD_INVOCATIONS):
        raise ValueError("The stopped continuation and original ledgers have inconsistent identities")
    for unit, archived in ((systemd.UNIT, old_service), (prior.FAILED_UNIT, failed), (prior.UNIT, account)):
        _closed(unit, archived)
    for row in original["preparation"]:
        if fingerprint(_local(parent, row["path"])) != row["sha256"]:
            raise ValueError("An original preparation receipt changed")
    _sealed_operations(parent, original["operations"], {"deck-v1"})
    _sealed_operations(previous, stopped["operations"])
    return original, stopped


def _book_ref(path, pin, book):
    return {"path": path, "sha256": pin, "cpu_seconds": book["cpu_seconds"],
            "gpu_reserved_seconds": book["gpu_reserved_seconds"]}


def _old_invocations(original, stopped):
    rows = [*original["operations"], *original["preparation"], *stopped["operations"]]
    return set(OLD_INVOCATIONS) | {r["invocation"] for r in rows if r.get("invocation")}


def _environment(previous, device):
    account = read(_local(previous, PREVIOUS_ACCOUNT), PREVIOUS_ACCOUNT_PIN)
    request = read(_local(previous, prior.REQUEST), account["launch_request_sha256"])
    return {**request["environment"], "CUDA_VISIBLE_DEVICES": "0" if device == "gpu" else ""}


def _source(directory, parent, commit):
    if directory in (ORIGINAL, PREVIOUS_CHECKOUT, parent.parents[1]) or directory.resolve() != directory:
        raise ValueError("Launch requires a separate reviewed checkout")
    for tree, expected in ((ORIGINAL, prior.ORIGINAL_SOURCE), (PREVIOUS_CHECKOUT, PREVIOUS_SOURCE)):
        if prior._checkout(tree, expected["commit"]) != expected:
            raise ValueError(f"The earlier immutable checkout changed: {tree}")
    source = prior._checkout(directory, commit)
    names = [WINDOW_FILE, "tools/kyu_joint_runtime.py", "tools/joint_continuation/runtime.py",
             *["tools/joint_continuation/" + n for n in ("resumed_run.py", "resumed_evidence.py", "resumed_runtime.py")]]
    subprocess.run(["git", "-C", str(directory), "ls-files", "--error-unmatch", "--", *names],
                   check=True, capture_output=True, timeout=10)
    if any(not _local(directory, name).is_file() for name in names):
        raise ValueError("The reviewed checkout lacks a required tracked file")
    return source


def _baseline(parent, previous, run, pin):
    if __package__:
        from .resumed_evidence import baseline
    else:
        from resumed_evidence import baseline
    baseline(parent, previous, run, pin)


def _argv(parent, previous, run, pin, directory):
    return [str(ORIGINAL / ".cache/venvs/cuda/bin/python"), str(directory / "tools/joint_continuation/resumed_run.py"),
            str(parent), str(previous), str(run), "--freeze-sha256", pin]


def _operations(parent, previous, run, provenance, used):
    for dest in _local(run, "operations").glob("*"):
        for name in ("start.json", "receipt.json", "submission.json"):
            _local(run, dest.relative_to(run) / name)
        start = read(dest / "start.json")
        receipt = read(dest / "receipt.json")
        device, limit = start["device"], start["limit_seconds"]
        utc = datetime.fromisoformat(start["utc"])
        available = (datetime.fromisoformat(END) - utc).total_seconds()
        if (start.get("provenance") != provenance or device not in ("gpu", "cpu") or utc < datetime.fromisoformat(START)
                or type(limit) is not int or not 0 < limit + 4 <= available or start["affinity"] != CPUS
                or start["cwd"] != str(ORIGINAL) or not start["command"]):
            raise ValueError(f"Auxiliary operation differs from the December 10 allowance: {dest.name}")
        command = start["command"]
        if device == "gpu" and command[:6] != _gpu_locks(parent):
            raise ValueError(f"GPU operation lacks the original locks: {dest.name}")
        program = ["/usr/bin/timeout", "--kill-after=2s", str(limit), *command]
        if device == "gpu":
            program = ["/usr/bin/flock", "--nonblock", str(run / "gpu.lock"), *program]
        expected = systemd._command(start["unit"], ORIGINAL, limit + 4, device, program, dest,
                                    environment=_environment(previous, device))
        if start["program"] != program or start["systemd_command"] != expected:
            raise ValueError(f"Auxiliary argv or limits differ from the service request: {dest.name}")
        if receipt["invocation"] is not None:
            state = receipt["service"]
            result = int(state["ExecMainStatus"])
            if state["ExecMainCode"] != "1":
                result += 128
            if state["Result"] != "success" and not result:
                result = 1
            if receipt["exit"] != result or int(state["ExecMainStartTimestampMonotonic"]) < 1e6 * start["monotonic_s"]:
                raise ValueError(f"Auxiliary result differs from systemd: {dest.name}")
    return prior._operation_receipts(run, used, AUX)


def launch(parent, previous, run, pin, source_commit):
    provenance = _study(parent, previous, run, pin)
    if sorted(os.sched_getaffinity(0)) != CPUS:
        raise ValueError("Launch requires the four assigned physical cores")
    with systemd._admission(run):
        if any(os.path.lexists(run / name) for name in PRODUCTION_FILES):
            raise FileExistsError("The December 10 run already has a request or production evidence")
        systemd._require_absent_unit(UNIT)
        source = _source(SOURCE, parent, source_commit)
        old = _archives(parent, previous)
        ops = _operations(parent, previous, run, provenance, _old_invocations(*old))
        prior._check_inputs(parent, read(run / "freeze.json", pin))
        _baseline(parent, previous, run, pin)
        systemd._check_no_gpu_job(run)
        with production_locks(parent):
            gpu = prior._gpu_idle()
        environment = _environment(previous, "gpu")
        argv = _argv(parent, previous, run, pin, SOURCE)
        limit = systemd._limit(48 * 3600, GAME_END, start=START)
        command = systemd._command(UNIT, ORIGINAL, limit, "gpu", argv, environment=environment)
        request = {**clock_identity(), **provenance, "unit": UNIT, "argv": argv, "limit_seconds": limit,
                   "source": prior.ORIGINAL_SOURCE, "previous_source": PREVIOUS_SOURCE, "resumed_source": source,
                   "resumed_checkout": str(SOURCE), "working_directory": str(ORIGINAL), "systemd_command": command,
                   "remainder_sha256": fingerprint(run / "remainder.json"), "prelaunch_operations": ops,
                   "environment": environment, "gpu_before_launch": gpu}
        create(run / REQUEST, request)
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        create(run / SUBMISSION, {**clock_identity(), "returncode": result.returncode, "stdout": result.stdout,
                                   "stderr": result.stderr})
        result.check_returncode()
    return request


def _request(parent, previous, run, pin):
    provenance = _study(parent, previous, run, pin)
    req = read(run / REQUEST)
    directory = Path(req["resumed_checkout"])
    source = _source(directory, parent, req["resumed_source"]["commit"])
    argv = _argv(parent, previous, run, pin, directory)
    environment = _environment(previous, "gpu")
    limit = req["limit_seconds"]
    issued = datetime.fromisoformat(req["utc"])
    available = (datetime.fromisoformat(GAME_END) - issued).total_seconds()
    if (any(req[k] != v for k, v in provenance.items()) or req["source"] != prior.ORIGINAL_SOURCE
            or req["previous_source"] != PREVIOUS_SOURCE or req["resumed_source"] != source
            or req["unit"] != UNIT or req["working_directory"] != str(ORIGINAL) or req["argv"] != argv
            or req["boot_id"] != clock_identity()["boot_id"] or req["environment"] != environment
            or req["remainder_sha256"] != fingerprint(run / "remainder.json")
            or fingerprint(directory / WINDOW_FILE) != provenance["window_sha256"]
            or issued < datetime.fromisoformat(START) or type(limit) is not int or not 0 < limit + 3 <= available
            or req["systemd_command"] != systemd._command(UNIT, ORIGINAL, limit, "gpu", argv, environment=environment)):
        raise ValueError("The request differs from the authorized December 10 service")
    for row in req["prelaunch_operations"]:
        path = _local(run, row["path"])
        if path.parent.parent != run / "operations" or path.name != "receipt.json":
            raise ValueError("Invalid prelaunch operation path")
        read(path, row["sha256"])
    return req


def _identity(run, req):
    keys = ("source", "previous_source", "resumed_source", "freeze_sha256", "window_sha256",
            "previous_costs_sha256", "previous_account_sha256", "remainder_sha256")
    return {**{key: req[key] for key in keys}, "launch_request_sha256": fingerprint(run / REQUEST)}


def service_origin(parent, previous, run, pin):
    req = _request(parent, previous, run, pin)
    old = _archives(parent, previous)
    state = prior._unit(UNIT)
    prior._properties(state, req, unit=UNIT, excluded_invocations=_old_invocations(*old))
    prior._check_inputs(parent, read(run / "freeze.json", pin))
    process, inv, gpu = prior._running_controller(run, req, state, unit=UNIT, deadline=GAME_END,
        checkout=req["resumed_checkout"], production_files=PRODUCTION_FILES)
    return {**clock_identity(), **_identity(run, req), "invocation": inv, "process": process, "systemd": state,
            "working_directory": str(ORIGINAL), "gpu_before_work": gpu}


def _settled(parent, previous, run, pin):
    req = _request(parent, previous, run, pin)
    state = prior._unit(UNIT)
    start, end, cpu = systemd._counter(state)
    prior._properties(state, req, unit=UNIT, excluded_invocations=OLD_INVOCATIONS)
    invocation = state["InvocationID"]
    identity = _identity(run, req)
    origin_path = _local(run, "origin.json")
    if origin_path.is_file():
        origin = read(origin_path)
        proc = origin["process"]
        if (any(origin[k] != v for k, v in identity.items()) or origin["invocation"] != invocation
                or origin["boot_id"] != req["boot_id"] or proc["pid"] != int(state["ExecMainPID"])
                or proc["argv"] != req["argv"] or Path(proc["cgroup"]).name != UNIT or proc["affinity"] != CPUS):
            raise ValueError("The stopped service differs from its recorded origin")
    elif (any(any((run / name).glob("*")) for name in ("games", "blocks", "invocations", "schedules"))
          or any(os.path.lexists(run / name) for name in ("selection.json", "confirmation-budget.json",
                                                          "production-stop.json", "gpu-preflight.json"))):
        raise ValueError("Production evidence exists without a service origin")
    return {**identity, "boot_id": req["boot_id"], "invocation": invocation, "service": state,
            "cpu_ns": cpu, "gpu_reserved_seconds": (end - start) / 1e6}


def _saved_account(run, receipt):
    path = prior._account_file(run, receipt)
    if set(path.parent.iterdir()) != {path} or path.resolve() != path:
        raise ValueError("Expected exactly one December 10 service receipt")
    saved = read(path)
    stable = set(receipt["service"]) - {"TasksCurrent", "ControlGroup"}
    if (any(saved.get(k) != v for k, v in receipt.items() if k != "service")
            or any(saved["service"].get(k) != receipt["service"][k] for k in stable)):
        raise ValueError("The final December 10 service differs from its saved accounting")
    return saved


def settled_receipt(parent, previous, run, pin):
    return _saved_account(run, _settled(parent, previous, run, pin))


def settle(parent, previous, run, pin):
    receipt = _settled(parent, previous, run, pin)
    path = prior._account_file(run, receipt)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        create(path, receipt)
    _saved_account(run, receipt)
    return {"path": str(path.relative_to(run)), "sha256": fingerprint(path),
            **{k: receipt[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds")}}


def status(parent, previous, run, pin):
    provenance = _study(parent, previous, run, pin, prepared=False)
    return {**prior._status(run, pin, prior._unit(UNIT), REQUEST), **provenance}


def _gpu_locks(parent):
    return ["/usr/bin/flock", "--nonblock", str(parent.parent / ".kenggo-gpu.lock"),
            "/usr/bin/flock", "--nonblock", str(parent / "gpu.lock")]


def run_aux(parent, previous, run, pin, name, device, seconds, command, *, preparation=False):
    provenance = _study(parent, previous, run, pin, prepared=not preparation)
    if not command or device not in ("cpu", "gpu") or preparation and device != "cpu":
        raise ValueError("Expected a command and device, with CPU required for preparation")
    _archives(parent, previous)
    if device == "gpu":
        if systemd.unit_fields(UNIT).get("LoadState") != "not-found":
            settled_receipt(parent, previous, run, pin)
        with production_locks(parent):
            prior._gpu_idle()
        command = [*_gpu_locks(parent), *command]
    return systemd.run_aux(run, AUX + name, device, seconds, command, start_utc=START, end_utc=END,
                           production_unit=UNIT, cwd=ORIGINAL, environment=_environment(previous, device),
                           provenance=provenance)


def settle_aux(parent, previous, run, pin, name):
    _study(parent, previous, run, pin, prepared=False)
    folder = systemd._operation(run, AUX + name).relative_to(run)
    for file in ("start.json", "receipt.json", "submission.json"):
        _local(run, folder / file)
    return systemd.settle_aux(run, AUX + name)


def costs(parent, previous, run, pin):
    provenance = _study(parent, previous, run, pin)
    original, stopped = _archives(parent, previous)
    used = _old_invocations(original, stopped)
    service = settled_receipt(parent, previous, run, pin)
    if service["invocation"] in used:
        raise ValueError("Repeated December 10 production invocation")
    used.add(service["invocation"])
    operations = _operations(parent, previous, run, provenance, used)
    path = prior._account_file(run, service)
    production = {"path": str(path.relative_to(run)), "sha256": fingerprint(path),
                  **{k: service[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds")}}
    current = [production, *operations]
    gpu = sum(r["gpu_reserved_seconds"] for r in current)
    cpu = sum(r["cpu_ns"] for r in current) / 1e9
    elapsed = max(0, -remaining(START))
    bound = max(0, min(elapsed, 48 * 3600) * len(CPUS) - cpu)
    return {"schema": "kyu_joint_resumed_costs_v1", **provenance, "as_of_utc": clock_identity()["utc"],
            "original": _book_ref(prior.OLD_COSTS, prior.OLD_COSTS_PIN, original),
            "previous": _book_ref(PREVIOUS_COSTS, PREVIOUS_COSTS_PIN, stopped), "production": production,
            "operations": operations, "cpu_seconds": stopped["cpu_seconds"] + cpu,
            "gpu_reserved_seconds": stopped["gpu_reserved_seconds"] + gpu,
            "window_cpu_seconds": cpu, "window_gpu_reserved_seconds": gpu,
            "elapsed_since_allowance_start_seconds": elapsed, "window_unmetered_cpu_seconds_upper_bound": bound,
            "unmetered_local_cpu_seconds_upper_bound": stopped["unmetered_local_cpu_seconds_upper_bound"] + bound,
            "scope": ("The stopped December 7 ledger includes the original December 6 ledger. The December 10 "
                      "window adds whole-service CPU time and GPU reservation time for production and all "
                      "auxiliary work, including failed operations. The upper bound for unmetered CPU adds "
                      "the prior bound and up to eight logical CPUs during the new allowance minus metered CPU.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("launch", "status", "settle", "costs", "aux", "prep-aux", "settle-aux"):
        sub = actions.add_parser(action)
        for name in ("parent", "previous", "run"):
            sub.add_argument(name, type=Path)
        sub.add_argument("--freeze-sha256", required=True)
        if action == "launch":
            sub.add_argument("--source-commit", required=True)
        if action == "costs":
            sub.add_argument("--output", type=Path)
        if action in ("aux", "prep-aux", "settle-aux"):
            sub.add_argument("name")
        if action == "aux":
            sub.add_argument("device", choices=("cpu", "gpu"))
        if action in ("aux", "prep-aux"):
            sub.add_argument("seconds", type=int)
            sub.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    paths = (args.parent.resolve(), args.previous.resolve(), args.run.resolve(), args.freeze_sha256)
    if args.action in ("aux", "prep-aux"):
        return run_aux(*paths, args.name, getattr(args, "device", "cpu"), args.seconds, args.command,
                       preparation=args.action == "prep-aux")
    if args.action == "settle-aux":
        result = settle_aux(*paths, args.name)
    elif args.action == "launch":
        result = launch(*paths, args.source_commit)
    else:
        result = {"status": status, "settle": settle, "costs": costs}[args.action](*paths)
    if getattr(args, "output", None):
        run = paths[2]
        target = args.output.absolute()
        if not target.is_relative_to(run):
            parser.error("Save the cost snapshot inside the December 10 run")
        create(_local(run, target.relative_to(run)), result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
