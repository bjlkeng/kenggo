"""Replay the sealed 2,300 light-direct slots with the expanded-data checkpoint."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from datetime import datetime, timedelta
import fcntl
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import resource
import signal
from time import monotonic, process_time
import traceback
import zlib

import kenggo
from kenggo.rank_gap_study import ACTIVE, SCRATCH, WARM, placement_for, study_for
from kenggo.checkpoints import save_json
from joint_continuation.run import GpuMonitor
import kyu_cross_rank_game as cross
from kyu_cross_rank_runtime import CPUS, clock_identity, create, fingerprint, process_identity, read, remaining
from kyu_gpu_batch import run_pool
from kyu_joint_evidence import init_checker, signatures
from kyu_joint_game import JointGameWorker, verify_joint_game
from kyu_joint_human import human_inputs
from kyu_joint_runtime import _active_pids, unit_fields
from kyu_joint_schedule import CONFIG, digest, make_slots
from rank_gap_retrain_gpu import RetrainedFactory, RetrainedWorker, selected_policy, validate_preflight, warm
from run_kyu_joint import Window


ROOT = Path(__file__).resolve().parents[1]
NAME = "e2-rank-gap-retrain-2026-12-12"
UNIT = "kenggo-gap-retrain-matches-20261212.service"
OLD = "runs/e4-light-direct-100-2026-12-11"
OLD_REFS = {
    "old_freeze": {"path": f"{OLD}/freeze.json",
                   "sha256": "8a40057aacf99b1c91320d50b6e49ece2850d77636dca45991ed641b286503c1"},
    "old_schedule": {"path": f"{OLD}/schedule-v1.json",
                     "sha256": "af838f73d20e686773ab9bfb3bee792b1f81d820a77ef02c2251097b8c33fcf6"},
    "old_summary": {"path": f"{OLD}/publication/summary-v1.json",
                    "sha256": "3804585cd322ecacb3b9a1823330dc642e92c2fd34b72cc4e86db575accb3b10"},
}
METHOD = "direct_light"
BLOCK = 92
SLOT_SHA = "d6887bd0d56bd26e75624d3a7d0dc89522174855d4dbd810f9a27d4985570f71"
FILES = (
    "tools/rank_gap_retrain_games.py", "tools/rank_gap_retrain_gpu.py", "tools/kyu_joint_game.py",
    "tools/kyu_cross_rank_game.py", "tools/kyu_joint_schedule.py", "tools/kyu_gpu_batch.py",
    "tools/kyu_gpu_engine.py", "tools/kyu_gpu_move_probe.py", "tools/kyu_joint_human.py",
    "tools/kyu_joint_evidence.py", "src/kenggo/rollout_search.py", "src/kenggo/calibration_matches.py",
    "src/kenggo/learned_agent.py", "src/kenggo/learner.py", "src/kenggo/encoding.py",
    "src/kenggo/katago_referee.py", "src/kenggo/katago_human.py", "src/kenggo/adjudication.py",
    "src/kenggo/go.py", "src/kenggo/match_sgf.py", "src/kenggo/matches.py", "src/kenggo/rollout_pilot.py",
)
ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError, OverflowError, EOFError, zlib.error)


def matched_slots(frozen, schedule, summary):
    slots = make_slots(frozen, "confirm", [METHOD], 50, offset=4)
    ids = [s["id"] for s in slots]
    if (len(slots) != 2300 or len(set(ids)) != 2300 or digest(slots) != SLOT_SHA
            or schedule["audit"]["slots_sha256"] != SLOT_SHA or schedule["slots"] != ids
            or summary["schedule_sha256"] != OLD_REFS["old_schedule"]["sha256"]
            or summary["method"] != METHOD or [r["id"] for r in summary["rows"]] != ids):
        raise ValueError("Slots, open positions, seeds or original IDs differ from the sealed study")
    return slots


def design(run, selected_pin, cutoff):
    if (Path(cross.__file__).resolve().parent != ROOT / "tools"
            or Path(kenggo.__file__).resolve().parent != ROOT / "src/kenggo"):
        raise ValueError("Game modules must load from the selected source checkout")
    old, schedule, summary = [read(ROOT / ref["path"], ref["sha256"]) for ref in OLD_REFS.values()]
    slots = matched_slots(old, schedule, summary)
    protocol = old["protocol"]
    if (old["config_sha256"] != fingerprint(CONFIG) or old["human_inputs"] != human_inputs()
            or old["search_budgets"] != JointGameWorker.options_for_game() or protocol["four_core_affinity"] != CPUS
            or (protocol["workers"], protocol["policy_batch"], protocol["block_size"], protocol["gpu"]) !=
            (4, 1, BLOCK, cross.DEVICE)):
        raise ValueError("GPU engine, search settings, block size or placement differs from the original")
    selected_ref = {"path": f"runs/{run.name}/training/selected.json", "sha256": selected_pin}
    selected = read(run / "training/selected.json", selected_pin)
    policy = selected_policy(run, selected, old["checkpoint"])
    return ({"schema": "rank_gap_retrain_game_freeze_v1", **OLD_REFS, "selected": selected_ref, **policy,
             "old_checkpoint": old["checkpoint"], "method": METHOD, "slots_sha256": SLOT_SHA, "scheduled": len(slots),
             "workers": 4, "affinity": CPUS, "gpu": cross.DEVICE, "precision": "FP32", "policy_batch": 1,
             "block_size": BLOCK, "game_cutoff_utc": cutoff, "gpu_referee": old["gpu_referee"],
             "human_inputs": old["human_inputs"], "code_sha256": {p: fingerprint(ROOT / p) for p in FILES}}, slots)


def prepare(run, selected_pin, cutoff):
    stamp = datetime.fromisoformat(cutoff)
    if stamp.utcoffset() != timedelta(0) or not 0 < remaining(cutoff) <= 12 * 3600:
        raise ValueError("Expected a UTC cutoff within the next 12 hours")
    frozen, _ = design(run, selected_pin, cutoff)
    matches = run / "matches"
    matches.mkdir()
    create(matches / "freeze.json", frozen)
    return fingerprint(matches / "freeze.json")


def inputs(run, pin):
    frozen = read(run / "matches/freeze.json", pin)
    expected, slots = design(run, frozen["selected"]["sha256"], frozen["game_cutoff_utc"])
    if frozen != expected:
        raise ValueError("Frozen match inputs no longer reproduce")
    return frozen, slots


@contextmanager
def session_lock(matches):
    with (matches / "session.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def submission(run, pin):
    path = run / "operations/submit-matches.json"
    request = read(path)
    source = read(run / "operations/source-matches.json", request["source_sha256"])
    if (request["phase"] != "matches" or request["unit"] != study_for(run).unit("matches") or request["input_sha256"] != pin
            or source["phase"] != "matches"):
        raise ValueError("Submitted service refers to a different game freeze or source")
    return request, source, fingerprint(path)


def service_origin(run, pin):
    invocation = os.environ.get("INVOCATION_ID")
    proc = process_identity(os.getpid())
    unit = unit_fields(study_for(run).unit("matches"))
    request, source, submitted_pin = submission(run, pin)
    if (Path(source["path"]).resolve() != ROOT or request["argv"][-len(proc["argv"]):] != proc["argv"]
            or not invocation or unit.get("InvocationID") != invocation or unit.get("Id") != study_for(run).unit("matches")
            or proc["cgroup"] != unit.get("ControlGroup") or Path(proc["cgroup"]).name != study_for(run).unit("matches")
            or ACTIVE != placement_for(run) or proc["affinity"] != list(ACTIVE.cpus)
            or not ACTIVE.matches(unit) or unit.get("CPUAccounting") != "yes"
            or unit.get("Restart") != "no" or unit.get("KillMode") != "control-group"
            or unit.get("RemainAfterExit") != "yes" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
            or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"):
        raise RuntimeError("Game process, service, GPU or CPU placement differs from the approved run")
    return {**clock_identity(), "freeze_sha256": pin, "invocation": invocation, "process": proc,
            "systemd": unit, "submitted_sha256": submitted_pin, "source_sha256": request["source_sha256"]}


def unresolved(slot, reason, **evidence):
    return {"id": slot["id"], "verified": False, "outcome": "U", "reason": reason,
            "worker_wall_s": None, "placement_ok": None, **evidence}


def save_result(folder, plan_pin, slots, index, row, worker_pid, cpu_s):
    slot = slots[index]
    if (row.keys() != {"id", "receipt_sha256"} or row["id"] != slot["id"]
            or not re.fullmatch("[0-9a-f]{64}", row["receipt_sha256"])
            or type(worker_pid) is not int or worker_pid <= 0 or not math.isfinite(cpu_s) or cpu_s < 0):
        raise ValueError("Worker returned an invalid game result")
    create(folder / "receipts" / (slot["id"] + ".json"),
           {"plan_sha256": plan_pin, "index": index, **row, "worker_pid": worker_pid, "worker_cpu_s": cpu_s})


def verify_one(job):
    from kyu_joint_evidence import checker
    matches, slot, pin, signature, signature_pin, invocation, broker = job
    receipt_pin = signature["receipt_sha256"]
    try:
        receipt = verify_joint_game(matches, slot, pin, receipt_pin, checker, worker_type=RetrainedWorker)
        identity = receipt["identity"]
        if (signature["worker_pid"] != receipt["pid"] or receipt["invocation_id"] != invocation
                or identity is not None and identity["broker"] != broker
                or not math.isfinite(receipt["wall_s"]) or receipt["wall_s"] < 0
                or not math.isfinite(receipt["cpu_s"]) or receipt["cpu_s"] < 0):
            raise ValueError("Game receipt differs from the worker, policy, invocation or costs")
        row = {"id": slot["id"], "verified": receipt["verified"],
               "outcome": receipt["result"] if receipt["verified"] else "U", "reason": receipt["reason"],
               "plies": receipt["plies"], "placement_ok": bool(identity), "worker_wall_s": receipt["wall_s"],
               "worker_cpu_s": receipt["cpu_s"], "status": receipt["status"], "receipt_sha256": receipt_pin,
               "sgf_sha256": receipt["artifacts"].get("match.sgf")}
    except ERRORS as exc:
        row = unresolved(slot, "evidence_verification_error", error=f"{type(exc).__name__}: {exc}",
                         receipt_sha256=receipt_pin)
    if checker.analysis is not None:
        raise RuntimeError("Offline replay opened a neural engine")
    row.update(signature_sha256=signature_pin, pool_worker_cpu_s=signature["worker_cpu_s"])
    return row


def missing(matches, slot):
    directory = matches / "games" / slot["id"]
    if not directory.exists():
        return unresolved(slot, "not_started")
    if (directory / "receipt.json").is_file():
        return unresolved(slot, "unsigned_original", receipt_sha256=fingerprint(directory / "receipt.json"))
    return unresolved(slot, "attempt_without_final_receipt")


def replay_block(matches, folder, slots, offset, pin, invocation, broker, preflight_pin):
    if not (folder / "plan.json").exists():
        return [missing(matches, s) for s in slots]
    ids = [s["id"] for s in slots]
    plan = read(folder / "plan.json")
    plan_pin = fingerprint(folder / "plan.json")
    if (plan["freeze_sha256"] != pin or plan["invocation"] != invocation or plan["offset"] != offset
            or plan["preflight_sha256"] != preflight_pin or plan["slots"] != ids or broker is None):
        raise ValueError("Block differs from its original slots, placement or broker preflight")
    done = folder / "done.json"
    block_signs = None
    if done.is_file():
        data = read(done)
        if data["plan_sha256"] != plan_pin:
            raise ValueError("Completed block does not belong to this dispatch")
        block_signs = signatures(data["execution"], slots)
    signs = folder / "receipts"
    if {p.stem for p in signs.glob("*.json")} - set(ids):
        raise ValueError("Unknown or duplicate game signature in the block")
    jobs, results = [], {}
    for index, slot in enumerate(slots):
        key = slot["id"]
        path = signs / (key + ".json")
        if not path.is_file():
            results[key] = missing(matches, slot)
            continue
        try:
            signature = read(path)
            if (signature["id"] != key or signature["index"] != index or signature["plan_sha256"] != plan_pin
                    or not re.fullmatch("[a-f0-9]{64}", signature["receipt_sha256"])
                    or type(signature["worker_pid"]) is not int or signature["worker_pid"] <= 0
                    or not math.isfinite(signature["worker_cpu_s"]) or signature["worker_cpu_s"] < 0
                    or block_signs is not None and (block_signs[key] != signature["receipt_sha256"]
                        or signature["worker_pid"] not in data["execution"]["worker_pids"])):
                raise ValueError("Game signature differs from its block, worker or receipt")
            jobs.append((matches, slot, pin, signature, fingerprint(path), invocation, broker))
        except ERRORS as exc:
            results[key] = unresolved(slot, "invalid_signature", error=f"{type(exc).__name__}: {exc}")
    if jobs:
        with ProcessPoolExecutor(max_workers=min(ACTIVE.workers, len(jobs)), mp_context=get_context("spawn"),
                                 initializer=init_checker) as pool:
            for row in pool.map(verify_one, jobs):
                results[row["id"]] = row
    return [results[k] for k in ids]


def play(run, pin):
    frozen, slots = inputs(run, pin)
    matches = run / "matches"
    with session_lock(matches):
        origin = service_origin(run, pin)
        create(matches / "origin.json", origin)
        for name in ("games", "blocks"):
            (matches / name).mkdir()
        start = monotonic()
        window = Window(frozen["game_cutoff_utc"])
        current = 0

        def progress(phase, **details):
            save_json(matches / "progress.json", {**clock_identity(), "phase": phase, "block": current,
                      "freeze_sha256": pin, "invocation": origin["invocation"], **details}, replace=True)

        def stop(reason, **details):
            usage = resource.getrusage(resource.RUSAGE_CHILDREN)
            record = {**clock_identity(), "freeze_sha256": pin, "invocation": origin["invocation"],
                      "reason": reason, "last_block": current, "wall_s": monotonic() - start,
                      "controller_cpu_s": process_time(),
                      "reaped_child_cpu_s": usage.ru_utime + usage.ru_stime, **details}
            create(matches / "production-stop.json", record)
            progress("stopped", reason=reason)

        def preempt(signum, frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, preempt)
        try:
            with GpuMonitor(matches, origin["process"]["cgroup"]) as monitor:
                if not monitor.wait_for_device(window, progress):
                    return stop("game_deadline")
                progress("warming_gpu")
                client, preflight = warm(frozen, pin, origin)
                create(matches / "gpu-preflight.json", preflight)
                preflight_pin = fingerprint(matches / "gpu-preflight.json")
                broker = preflight["broker"]
                for offset in range(0, len(slots), BLOCK):
                    if not monitor.wait_for_device(window, progress):
                        return stop("game_deadline")
                    segment = slots[offset:offset + BLOCK]
                    if any(os.path.lexists(matches / "games" / s["id"]) for s in segment):
                        raise ValueError("Refusing a second attempt at a game")
                    current += 1
                    folder = matches / "blocks" / f"{current:04d}"
                    folder.mkdir()
                    (folder / "receipts").mkdir()
                    plan = {**clock_identity(), "freeze_sha256": pin, "invocation": origin["invocation"],
                            "preflight_sha256": preflight_pin, "offset": offset, "slots": [s["id"] for s in segment]}
                    create(folder / "plan.json", plan)
                    plan_pin = fingerprint(folder / "plan.json")
                    progress("playing", first=segment[0]["id"])
                    batch = run_pool(client, RetrainedFactory(str(matches), pin, segment, broker), segment,
                                     workers=4, max_batch=1, timeout_s=max(1, window.left() - 15),
                                     on_result=lambda *args: save_result(folder, plan_pin, segment, *args))
                    signatures(batch, segment)
                    create(folder / "done.json", {**clock_identity(), "plan_sha256": plan_pin, "execution": batch})
                    progress("verifying_originals")
                    rows = replay_block(matches, folder, segment, offset, pin, origin["invocation"],
                                        broker, preflight_pin)
                    create(folder / "verified.json", {"plan_sha256": plan_pin,
                           "done_sha256": fingerprint(folder / "done.json"), "rows": rows})
                    if any(r.get("error") or r["placement_ok"] is False for r in rows):
                        raise ValueError("Original evidence or GPU placement failed independent block replay")
            stop("schedule_finished")
        except BaseException as exc:
            reason = ("game_deadline" if isinstance(exc, TimeoutError) and window.left() <= 20 else
                      "preempted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "interrupted")
            stop(reason, error=repr(exc), traceback=traceback.format_exc())
            if reason != "game_deadline":
                raise
        finally:
            signal.signal(signal.SIGTERM, previous)


def final_rows(matches, slots, pin, invocation, broker, preflight_pin):
    ids = {s["id"] for s in slots}
    blocks = {f"{1 + i // BLOCK:04d}" for i in range(0, len(slots), BLOCK)}
    if ({p.name for p in (matches / "games").glob("*")} - ids
            or {p.name for p in (matches / "blocks").glob("*")} - blocks):
        raise ValueError("Unexpected game or block outside the original schedule")
    rows = []
    for offset in range(0, len(slots), BLOCK):
        folder = matches / "blocks" / f"{1 + offset // BLOCK:04d}"
        segment = slots[offset:offset + BLOCK]
        try:
            fresh = replay_block(matches, folder, segment, offset, pin, invocation, broker, preflight_pin)
            archive = folder / "verified.json"
            if archive.exists():
                first = read(archive)
                if (first["plan_sha256"] != fingerprint(folder / "plan.json")
                        or first["done_sha256"] != fingerprint(folder / "done.json")
                        or [r["id"] for r in first["rows"]] != [s["id"] for s in segment]):
                    raise ValueError("First verification belongs to another block")
                for i, (a, b) in enumerate(zip(first["rows"], fresh, strict=True)):
                    if a != b:
                        fresh[i] = {**b, "verified": False, "outcome": "U", "reason": "conflicting_original_replay",
                                    "error": "The production and final replays returned different evidence"}
        except BrokenProcessPool:
            raise
        except ERRORS as exc:
            fresh = [unresolved(s, "invalid_block_evidence", error=f"{type(exc).__name__}: {exc}") for s in segment]
        rows.extend(fresh)
    return rows


def verify(run, pin):
    frozen, slots = inputs(run, pin)
    matches = run / "matches"
    if sorted(os.sched_getaffinity(0)) != CPUS:
        raise ValueError("Original replay requires the four assigned physical cores")
    with session_lock(matches):
        _, _, submitted_pin = submission(run, pin)
        launched = read(run / "operations/started-matches.json")
        costs = read(matches / "service-costs.json")
        unit = unit_fields(study_for(run).unit("matches"))
        if (launched["request_sha256"] != submitted_pin or costs["phase"] != "matches" or costs["unit"] != study_for(run).unit("matches")
                or costs["invocation_id"] != launched["systemd"]["InvocationID"] or costs["boot_id"] != launched["boot_id"]
                or unit.get("LoadState") != "not-found" and _active_pids(unit)):
            raise ValueError("Original match service has not settled or refers to a different study")
        invocation = costs["invocation_id"]
        origin_path = matches / "origin.json"
        origin = read(origin_path) if origin_path.exists() else None
        if origin is not None and (origin["freeze_sha256"] != pin or origin["systemd"]["Id"] != study_for(run).unit("matches")
                or origin["invocation"] != invocation or origin["submitted_sha256"] != submitted_pin
                or origin["boot_id"] != costs["boot_id"]):
            raise ValueError("Original game process differs from the settled service")
        preflight = matches / "gpu-preflight.json"
        preflight_pin = fingerprint(preflight) if preflight.exists() else None
        broker = None
        preflight_error = None
        if preflight_pin:
            try:
                broker = validate_preflight(read(preflight, preflight_pin), frozen, pin, origin)
            except ERRORS as error:
                preflight_error = f"{type(error).__name__}: {error}"
        rows = final_rows(matches, slots, pin, invocation, broker, preflight_pin)
        stopped = matches / "production-stop.json"
        terminal = read(stopped) if stopped.exists() else {"reason": "process_ended_without_stop"}
        if stopped.exists() and (terminal["freeze_sha256"] != pin or terminal["invocation"] != invocation):
            raise ValueError("Terminal record belongs to a different game service")
        records = {str(p.relative_to(matches)): fingerprint(p) for p in sorted((matches / "blocks").glob("*/*.json"))}
        result = {"schema": "rank_gap_retrain_verified_v1", **OLD_REFS, "freeze_sha256": pin,
                  "slots_sha256": SLOT_SHA, "method": METHOD, "selected": frozen["selected"],
                  "checkpoint": frozen["checkpoint"], "weights_sha256": frozen["weights_sha256"],
                  "origin_sha256": fingerprint(origin_path) if origin is not None else None,
                  "submitted_sha256": submitted_pin, "service_costs_sha256": fingerprint(matches / "service-costs.json"),
                  "preflight_sha256": preflight_pin, "preflight_error": preflight_error,
                  "stop_sha256": fingerprint(stopped) if stopped.exists() else None,
                  "stop_reason": terminal["reason"], "scheduled": len(slots),
                  "attempted": sum(1 for s in slots if (matches / "games" / s["id"]).is_dir()),
                  "verified_games": sum(r["verified"] for r in rows), "outcomes": dict(Counter(r["outcome"] for r in rows)),
                  "unresolved_reasons": dict(Counter(r["reason"] for r in rows if r["outcome"] == "U")),
                  "original_sha256": records, "rows": rows}
        output = matches / "verified.json"
        if output.exists():
            if read(output) != result:
                raise ValueError("Fresh final replay differs from the sealed verification")
        else:
            create(output, result)
        return fingerprint(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "play", "verify"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--selected-sha256")
    parser.add_argument("--cutoff-utc")
    parser.add_argument("--freeze-sha256")
    args = parser.parse_args()
    run = args.run.resolve()
    if run.parent != (ROOT / "runs").resolve() or run.name not in (WARM.name, SCRATCH.name) or (run / "matches").is_symlink():
        parser.error("Use the retraining study's own run directory")
    if args.stage == "prepare" and args.cutoff_utc and re.fullmatch("[0-9a-f]{64}", args.selected_sha256 or ""):
        print(prepare(run, args.selected_sha256, args.cutoff_utc))
    elif args.stage in ("play", "verify") and re.fullmatch("[0-9a-f]{64}", args.freeze_sha256 or ""):
        if args.stage == "play":
            play(run, args.freeze_sha256)
        else:
            print(verify(run, args.freeze_sha256))
    else:
        parser.error("Prepare requires --selected-sha256 and --cutoff-utc. Play and verify require --freeze-sha256.")


if __name__ == "__main__":
    main()
