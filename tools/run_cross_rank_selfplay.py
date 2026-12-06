"""Launch and supervise the two approved cross-rank self-play panels."""

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from kyu_cross_rank_runtime import (clock_identity, CPUS, create, fingerprint, GPU, MASK, now, process_identity,
                                    read, remaining, ROOT, UNIT, unit_fields)


BLOCK = 128


def require_source(freeze):
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),*args],text=True,timeout=30).strip()
    if (git("rev-parse","HEAD","HEAD^{tree}").splitlines() != [freeze["source_commit"],freeze["source_tree"]]
            or git("status","--short","--untracked-files=all")):
        raise ValueError("The self-play controller requires the clean frozen source commit and tree")


def remaining_slots(run, slots):
    return [s for s in slots if not (run/"games"/s["id"]).exists()]


def cost_checkpoint(run, slots, frozen, freeze_pin, elapsed):
    split = frozen["cost_checkpoint_slots"]
    first = slots[:split]
    if elapsed <= 0 or not math.isfinite(elapsed) or remaining_slots(run, first):
        raise ValueError("All first-pair attempts and a finite elapsed duration are required")
    per_panel = {}
    bad_placement = []
    faults = Counter()
    for s in first:
        p = run/"games"/s["id"]/"receipt.json"
        stats = per_panel.setdefault(s["panel"], {"slots":0, "verified":0, "worker_wall_s":0.0})
        stats["slots"] += 1
        if not p.is_file():
            faults["missing_receipt"] += 1
            continue
        row = read(p)
        if row["slot"] != s or row["freeze_sha256"] != freeze_pin or row["id"] != s["id"]:
            raise ValueError("Cost gate received a receipt for a different scheduled game")
        if not placement_ok(row, frozen):
            bad_placement.append(s["id"])
        if row["verified"]:
            stats["verified"] += 1
        else:
            faults[row["reason"]] += 1
        t = row["wall_s"]
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid game timing")
        stats["worker_wall_s"] += t
    work = sum(p["worker_wall_s"] for p in per_panel.values())
    projected = 0.0
    for name, stats in per_panel.items():
        share = elapsed*stats["worker_wall_s"]/work if work else None
        stats["effective_wall_s_per_slot"] = share/stats["slots"] if share is not None else None
        if share is not None:
            projected += share/stats["slots"]*(frozen["scheduled_games"][name]-stats["slots"])
    fraction = sum(faults.values())/split
    remaining_game_s = max(0.0, remaining(frozen["game_deadline_utc"]))
    return {"freeze_sha256":freeze_pin, "utc":now().isoformat(), "slots":split,"panels":per_panel,
            "gate_elapsed_s":elapsed,"games_per_hour":3600*split/elapsed, "fault_or_unverified_fraction":fraction,
            "faults":dict(faults),"bad_placement":bad_placement,"remaining_game_s":remaining_game_s,
            "remaining_projection_s":projected if work else None,
            "projected_within_game_window":projected<=remaining_game_s if work else None,
            "continue":not bad_placement and fraction<=frozen["cost_checkpoint"]["max_fault_or_unverified_fraction"],
            "projection_scope":"Observed wall from first service startup through the two-pair checkpoint, including game verification. "
                               "Allocate it by summed panel worker time, then weight by remaining scheduled games."}


def placement_ok(receipt, frozen):
    identity = receipt.get("identity")
    if not identity:
        return False
    masks = identity.get("affinities", {})
    return (identity.get("device")==frozen["gpu"] and
            set(masks)=={"worker","cuda_engine","native"} and
            all(value==[frozen["cpu_affinity"]] for value in masks.values()))


def check_prior(run, freeze_pin, resume):
    if (run/"production-stop.json").exists():
        raise FileExistsError("This production run has a terminal stop record")
    previous = sorted((run/"invocations").glob("*.json"))
    if bool(previous) != resume:
        raise ValueError("An original launch needs a new invocation and recovery needs an existing one")
    if not previous and ((run/"games").exists() or (run/"origin.json").exists()):
        raise ValueError("Existing game or launch evidence requires investigation")
    for path in previous:
        old = read(path)
        saved = read(run/"accounting"/("service-"+path.name))
        if (old["freeze_sha256"] != freeze_pin or saved["freeze_sha256"] != freeze_pin
                or saved["service"]["InvocationID"] != path.stem or saved["cpu_ns"] < 0):
            raise ValueError("Recovery requires the intact settled costs for each earlier invocation")


def launch(run, freeze_pin, resume):
    from kyu_cross_rank_schedule import load_schedule
    frozen, _ = load_schedule(run,freeze_pin)
    require_source(frozen)
    check_prior(run,freeze_pin,resume)
    if unit_fields().get("ActiveState") not in ("inactive","failed"):
        raise RuntimeError("The production service has not been released")
    limit = int(remaining(frozen["game_deadline_utc"]))
    if limit < 30 or remaining(frozen["start_utc"])>0:
        raise RuntimeError("Outside the frozen game window")
    py = ROOT/".cache/venvs/cuda/bin/python"
    env = {"PYTHONPATH":str(ROOT/"src"), "PYTHONNOUSERSITE":"1","PYTHONDONTWRITEBYTECODE":"1","CUDA_VISIBLE_DEVICES":"0",
           "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}
    command = [str(py), str(Path(__file__).resolve()), "run", str(run), "--freeze-sha256", freeze_pin]
    if resume:
        command.append("--resume")
    launch_cmd = ["systemd-run","--user","--unit="+UNIT,"--working-directory="+str(ROOT),
                  "-p","Type=exec","-p","Restart=no","-p","KillMode=control-group","-p","TimeoutStopSec=5s",
                  "-p","RemainAfterExit=yes","-p","CPUAccounting=yes","-p","CPUAffinity="+MASK,
                  "-p",f"RuntimeMaxSec={limit}s", *["--setenv="+k+"="+v for k,v in env.items()], *command]
    requests = run/"launch-requests"
    requests.mkdir(exist_ok=True)
    request = requests/f"request-{len(list(requests.glob('request-*.json')))+1:03d}.json"
    create(request, {**clock_identity(),"freeze_sha256":freeze_pin,"argv":command,"systemd_command":launch_cmd,
                     "source_commit":frozen["source_commit"],"environment":env,"resume":resume})
    subprocess.run(launch_cmd,check=True)
    print(f"Submitted {UNIT} for the frozen schedule at {request}",flush=True)


def supervised(run, freeze_pin, resume):
    from kenggo.checkpoints import save_json
    from kenggo.go import Game
    import kenggo
    import torch
    from kyu_cross_rank_game import GameFactory
    from kyu_cross_rank_schedule import load_schedule
    from kyu_gpu_batch import run_pool
    from kyu_gpu_move_probe import load_gpu_policy

    frozen, slots = load_schedule(run,freeze_pin)
    require_source(frozen)
    if (Path(kenggo.__file__).resolve().parent != ROOT/"src"/"kenggo" or os.environ.get("CUDA_VISIBLE_DEVICES")!="0"
            or sorted(os.sched_getaffinity(0))!=CPUS):
        raise RuntimeError("Wrong source, CUDA assignment or CPU affinity for production")
    identity = process_identity(os.getpid())
    system = unit_fields()
    inv = os.environ.get("INVOCATION_ID")
    if (not identity or not inv or system.get("InvocationID")!=inv or system.get("MainPID")!=str(os.getpid())
            or Path(identity["cgroup"]).name!=UNIT or system.get("Restart")!="no"
            or system.get("KillMode")!="control-group" or system.get("RemainAfterExit")!="yes"):
        raise RuntimeError("Use the dedicated bounded production service")
    check_prior(run,freeze_pin,resume)
    records = run/"invocations"
    records.mkdir(exist_ok=True)
    requests = sorted((run/"launch-requests").glob("request-*.json"))
    request = read(requests[-1])
    if (request["argv"]!=identity["argv"] or request["resume"]!=resume or request["freeze_sha256"]!=freeze_pin
            or request["boot_id"]!=clock_identity()["boot_id"]):
        raise RuntimeError("Live process differs from its launch request")
    begin = clock_identity()
    create(records/f"{inv}.json",{**begin,"process":identity,"systemd":system,"freeze_sha256":freeze_pin,
                                  "request":requests[-1].name,"request_sha256":fingerprint(requests[-1])})
    if not resume:
        create(run/"origin.json", {**begin,"freeze_sha256":freeze_pin,"source_commit":frozen["source_commit"]})
    origin = read(run/"origin.json")
    (run/"games").mkdir(exist_ok=True)
    blocks = run/"blocks"
    blocks.mkdir(exist_ok=True)
    start_remaining = max(0.0,remaining(frozen["game_deadline_utc"]))
    deadline = time.monotonic() + start_remaining
    def time_left():
        return min(remaining(frozen["game_deadline_utc"]),deadline-time.monotonic())
    def progress(phase, **details):
        save_json(run/"progress.json", {**clock_identity(),"freeze_sha256":freeze_pin,"invocation":inv,
                                       "phase":phase,**details},replace=True)
    def stop(reason):
        create(run/"production-stop.json", {**clock_identity(),"freeze_sha256":freeze_pin,"reason":reason,
               "invocation":inv,"scheduled":len(slots),"attempted":len(slots)-len(remaining_slots(run,slots))})
        progress("stopped", reason=reason)
    try:
        if time_left()<=20:
            stop("game_deadline")
            return
        progress("warming_gpu")
        client = load_gpu_policy()
        if torch.cuda.get_device_name(client.device)!=GPU:
            raise RuntimeError("Frozen RTX 3090 is unavailable")
        client.probabilities([Game.new()],["12k"])
        factory = GameFactory(str(run),freeze_pin)
        for n, start in enumerate(range(0,len(slots),BLOCK),1):
            if time_left()<=20:
                stop("game_deadline")
                return
            segment = slots[start:start+BLOCK]
            pending = remaining_slots(run,segment)
            if pending:
                folder = blocks/f"{n:03d}-{inv}"
                folder.mkdir()
                plan = {"freeze_sha256":freeze_pin,"utc":now().isoformat(),"invocation":inv,
                        "block":n,"slots":[s["id"] for s in pending]}
                create(folder/"plan.json",plan)
                progress("playing", block=n, block_slots=len(pending), admitted_before=start,
                         first_slot=pending[0]["id"], last_slot=pending[-1]["id"])
                batch = run_pool(client,factory,pending,workers=min(frozen["workers"],len(pending)),
                                 max_batch=frozen["max_batch"],timeout_s=max(.01,time_left()-12))
                if set(batch["batch_histogram"])!={1} or any(m!=CPUS for m in batch["worker_affinities"]):
                    raise RuntimeError("Unexpected policy batch size or worker CPU affinity")
                for s, row in zip(pending,batch["rows"],strict=True):
                    receipt = read(run/"games"/s["id"]/"receipt.json",row["receipt_sha256"])
                    if (row["id"]!=s["id"] or receipt["slot"]!=s or receipt["id"]!=s["id"]
                            or receipt["freeze_sha256"]!=freeze_pin or not placement_ok(receipt,frozen)):
                        raise RuntimeError("Completed slot identity or GPU placement differs")
                create(folder/"done.json", {**plan,"finished_utc":now().isoformat(),"execution":batch})
            if n==1:
                gate_path = run/"cost-checkpoint.json"
                if not gate_path.is_file():
                    elapsed = (now()-datetime.fromisoformat(origin["utc"])).total_seconds()
                    create(gate_path,cost_checkpoint(run,slots,frozen,freeze_pin,elapsed))
                gate = read(gate_path)
                if gate["freeze_sha256"]!=freeze_pin:
                    raise ValueError("Unexpected previous gate")
                if not gate["continue"]:
                    stop("cost_checkpoint_fault_or_placement")
                    return
        stop("schedule_finished")
    except Exception as exc:
        error = {"utc":now().isoformat(),"freeze_sha256":freeze_pin,"invocation":inv,"error":repr(exc)}
        create(records/f"{inv}.error",error)
        if time_left()<=20:
            stop("game_deadline")
            return
        progress("interrupted", error=repr(exc))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("launch","run"))
    p.add_argument("run",type=Path)
    p.add_argument("--freeze-sha256",required=True)
    p.add_argument("--resume",action="store_true",help="Continue only slots without an attempt after settling the prior service")
    a = p.parse_args()
    run = a.run.resolve()
    if a.action=="launch":
        with (run/"launch.lock").open("a") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX|fcntl.LOCK_NB)
            launch(run,a.freeze_sha256,a.resume)
    else:
        with (run/"controller.lock").open("a") as lock, (run/"gpu.lock").open("a") as gpu_lease:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(gpu_lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervised(run,a.freeze_sha256,a.resume)


if __name__ == "__main__":
    main()
