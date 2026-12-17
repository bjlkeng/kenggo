"""Launch and account for the two phases of the expanded KGS comparison."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from kenggo.rank_gap_study import CONFIRM, FINE, SCRATCH, WARM, placement_for, study_for
from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, read
from kyu_joint_runtime import PROPERTIES, _active_pids, unit_fields


NAME = WARM.name
BASE = WARM.base
UNITS = {phase: WARM.unit(phase) for phase in ("training", "matches", "queue")}
SECONDS = 12 * 3600


def git(directory, *args, env=None):
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True, env=env).strip()


def source_receipt(run, phase):
    return run / "operations" / f"source-{phase}.json"


def snapshot(run, phase, tree):
    root = run.parent.parent
    study = study_for(run)
    if tree != git(root, "write-tree") or git(root, "branch", "--show-current") != "main":
        raise ValueError("Snapshot requires the specified staged tree on main")
    subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", study.base, "HEAD"], check=True)
    receipt = source_receipt(run, phase)
    if receipt.exists():
        raise FileExistsError(receipt)
    parent = git(root, "rev-parse", "HEAD")
    commit = git(root, "commit-tree", tree, "-p", parent, "-m", f"KGS {phase} production snapshot")
    dest = Path.home() / ".cache" / f"kenggo-{study.prefix}-{study.date}-{phase}-{tree[:12]}"
    if dest.exists():
        raise FileExistsError(dest)
    # A private staging index belongs only to the source repository.
    clean_env = {k: v for k, v in os.environ.items() if k != "GIT_INDEX_FILE"}
    subprocess.run(["git", "clone", "--local", "--quiet", "--no-checkout", str(root), str(dest)],
                   check=True, env=clean_env)
    git(dest, "checkout", "--quiet", "--detach", commit, env=clean_env)
    for name in ("runs", ".cache", ".venv"):
        (dest / name).symlink_to(root / name, target_is_directory=True)
    if git(dest, "status", "--porcelain", env=clean_env) or git(dest, "rev-parse", "HEAD^{tree}", env=clean_env) != tree:
        raise ValueError("Snapshot does not reproduce the staged source")
    create(receipt, {**clock_identity(), "base": study.base, "parent": parent, "phase": phase, "path": str(dest),
                     "tree": tree, "commit": commit, "plan_sha256": fingerprint(dest / study.plan)})
    return fingerprint(receipt)


def frozen_root(run, phase, pin):
    source = read(source_receipt(run, phase), pin)
    root = Path(source["path"])
    if (source["base"] != study_for(run).base or source["phase"] != phase or git(root, "status", "--porcelain")
            or git(root, "rev-parse", "HEAD", "HEAD^{tree}").splitlines() != [source["commit"], source["tree"]]
            or (root / "runs").resolve() != run.parent):
        raise ValueError("Source or mounted run directory changed")
    return root


def environment(root):
    return {"PYTHONPATH": os.pathsep.join(str(root / part) for part in ("tools", "src")),
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "UV_OFFLINE": "1",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "0", "NVIDIA_TF32_OVERRIDE": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "KENGGO_KATAGO_REFERENCE": str(root / ".cache/katago-reference-komi-study/katago-reference"),
            "KENGGO_CHROMIUM": str(Path.home() / ".cache/ms-playwright/chromium-1187/chrome-linux/chrome")}


def submit(run, phase, root, source_pin, argv, seconds, input_pin):
    unit = study_for(run).unit(phase)
    ops = run / "operations"
    if unit_fields(unit).get("LoadState") != "not-found":
        raise RuntimeError(f"{unit} already exists")
    if phase != "queue":
        argv = ["/usr/bin/flock", "--exclusive", "--nonblock", "--no-fork", str(run.parent / ".kenggo-gpu.lock"), *argv]
    log = ops / f"{phase}.log"
    env = environment(root)
    if phase == "queue":
        env["CUDA_VISIBLE_DEVICES"] = ""
    placement = placement_for(run)
    settings = [s for s in PROPERTIES if not s.startswith(("CPUAffinity=", "CPUQuota="))]
    settings.extend([f"CPUAffinity={placement.mask}", f"CPUQuota={100 * placement.workers}%"])
    if study_for(run) in (FINE, CONFIRM):
        env["KENGGO_MATCH_STUDY"] = run.name
    cmd = ["systemd-run", "--user", "--unit=" + unit, "--working-directory=" + str(run.parent.parent),
           *["--property=" + value for value in settings],
           f"--property=RuntimeMaxSec={seconds}s", f"--property=StandardOutput=append:{log}",
           f"--property=StandardError=append:{log}",
           *[f"--setenv={k}={v}" for k, v in env.items()], *argv]
    request = ops / f"submit-{phase}.json"
    create(request, {**clock_identity(), "phase": phase, "unit": unit, "source_sha256": source_pin,
                     "input_sha256": input_pin, "runtime_max_seconds": seconds, "argv": cmd})
    subprocess.run(cmd, check=True)
    service = unit_fields(unit)
    if (not placement.matches(service)
            or service.get("NRestarts") != "0" or not service.get("InvocationID")):
        raise RuntimeError(f"Unexpected systemd registration for {unit}")
    create(ops / f"started-{phase}.json", {**clock_identity(), "systemd": service,
                                          "request_sha256": fingerprint(request)})
    print(f"{phase} {service['InvocationID']}", flush=True)


def settled(run, phase):
    started = run / "operations" / f"started-{phase}.json"
    if not started.exists():
        return None
    service = unit_fields(study_for(run).unit(phase))
    if service.get("LoadState") == "not-found":
        raise RuntimeError(f"The original {phase} unit is unavailable for accounting")
    if service.get("SubState") not in {"exited", "failed", "dead"} or service.get("MainPID") != "0":
        return None
    original = read(started)
    if (original["systemd"]["InvocationID"] != service.get("InvocationID") or service["NRestarts"] != "0"
            or not placement_for(run).matches(service)
            or _active_pids(service) or original["boot_id"] != clock_identity()["boot_id"]):
        raise ValueError("Cannot settle a different invocation or a live worker")
    begin = int(service["ExecMainStartTimestampMonotonic"])
    end = int(service["ExecMainExitTimestampMonotonic"])
    if not 0 < begin <= end or not int(service["CPUUsageNSec"]):
        raise ValueError("Incomplete service accounting")
    elapsed = (end - begin) / 1e6
    result = {"schema": "rank_gap_retrain_service_costs_v1", "phase": phase, "unit": study_for(run).unit(phase),
              "invocation_id": service["InvocationID"], "boot_id": original["boot_id"], "systemd": service,
              "cpu_seconds": int(service["CPUUsageNSec"]) / 1e9, "elapsed_seconds": elapsed,
              "gpu_reservation_seconds": 0 if phase == "queue" else elapsed, "exit_status": int(service["ExecMainStatus"]),
              "result": service["Result"]}
    output = run / phase / "service-costs.json"
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        saved = read(output)
        for key in ("invocation_id", "boot_id", "cpu_seconds", "elapsed_seconds", "exit_status", "result"):
            if saved[key] != result[key]:
                raise ValueError("Settled accounting changed")
        return saved
    create(output, result)
    return result


def await_settlement(run, phase):
    while True:
        result = settled(run, phase)
        if result is not None:
            return result
        time.sleep(30)


def auxiliary(run, root, name, command, timeout):
    ops = run / "operations"
    log = ops / f"{name}.log"
    started = clock_identity()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with log.open("x") as stream:
        try:
            status = subprocess.run(list(map(str, command)), cwd=run.parent.parent, timeout=timeout,
                                    env={**os.environ, **environment(root), "CUDA_VISIBLE_DEVICES": ""},
                                    stdout=stream, stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired:
            status = 124
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    stop = clock_identity()
    create(ops / f"{name}.json", {"argv": list(map(str, command)), "start": started, "stop": stop, "exit": status,
                                 "child_cpu_seconds": (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime),
                                 "elapsed_seconds": stop["monotonic_s"] - started["monotonic_s"],
                                 "gpu_reservation_seconds": 0, "log_sha256": fingerprint(log)})
    if status:
        raise RuntimeError(f"{name} exited {status}, see {log}")


def finish(run, pin):
    root = frozen_root(run, "matches", pin)
    train_cost = await_settlement(run, "training")
    if train_cost["result"] != "success" or train_cost["exit_status"]:
        raise RuntimeError("Training failed; accounting preserved before game admission")
    selected = run / "training/selected.json"
    selected_pin = fingerprint(selected)
    cpu = root / ".venv/bin/python"
    gpu = root / ".cache/venvs/cuda/bin/python"
    game = root / "tools/rank_gap_retrain_games.py"
    cutoff = datetime.now(timezone.utc) + timedelta(seconds=SECONDS)
    utc = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    auxiliary(run, root, "prepare-games", [cpu, game, "prepare", run, "--selected-sha256", selected_pin,
                                           "--cutoff-utc", utc], 600)
    freeze = fingerprint(run / "matches/freeze.json")
    submit(run, "matches", root, pin, list(map(str, [gpu, game, "play", run, "--freeze-sha256", freeze])),
           SECONDS, freeze)
    await_settlement(run, "matches")
    auxiliary(run, root, "replay-games", [cpu, game, "verify", run, "--freeze-sha256", freeze], 7200)
    reporter = "report_rank_gap_scratch.py" if study_for(run) == SCRATCH else "report_rank_gap_retrain.py"
    auxiliary(run, root, "publish", [cpu, root / "tools" / reporter, run], 3600)
    print("Original games verified and published", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("snapshot", "launch-training", "queue-matches", "finish", "status", "settle"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--phase", choices=("training", "matches"))
    parser.add_argument("--tree")
    parser.add_argument("--source-sha256")
    parser.add_argument("--additions-sha256")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if run.name not in (WARM.name, SCRATCH.name) or run.parent.name != "runs" or sorted(os.sched_getaffinity(0)) != CPUS:
        parser.error("Use the new run and the four reserved physical cores")
    if args.operation == "snapshot":
        if not args.tree or not args.phase:
            parser.error("snapshot needs --phase and --tree")
        print(snapshot(run, args.phase, args.tree))
    elif args.operation == "status":
        for phase in UNITS:
            info = unit_fields(study_for(run).unit(phase))
            print(phase, {k: info.get(k) for k in ("SubState", "MainPID", "InvocationID", "CPUUsageNSec", "Result")})
    elif args.operation == "settle":
        if not args.phase:
            parser.error("settle needs --phase")
        print(json.dumps(settled(run, args.phase)))
    elif not args.source_sha256:
        parser.error("An independently pinned source receipt is required")
    elif args.operation == "launch-training":
        root = frozen_root(run, "training", args.source_sha256)
        if fingerprint(run / "data/additions.json") != args.additions_sha256:
            parser.error("Training data differs from the requested SHA-256")
        command = [str(root / ".cache/venvs/cuda/bin/python"), "-m", "kenggo.rank_gap_retrain", str(run),
                   "--additions-sha256", args.additions_sha256]
        if study_for(run) == SCRATCH:
            command.append("--from-scratch")
        submit(run, "training", root, args.source_sha256, command, SECONDS, args.additions_sha256)
    elif args.operation == "queue-matches":
        root = frozen_root(run, "matches", args.source_sha256)
        command = [str(root / ".venv/bin/python"), str(root / "tools/run_rank_gap_retrain.py"), "finish",
                   str(run), "--source-sha256", args.source_sha256]
        submit(run, "queue", root, args.source_sha256, command, SECONDS * 2 + 4 * 3600, args.source_sha256)
    else:
        finish(run, args.source_sha256)


if __name__ == "__main__":
    main()
