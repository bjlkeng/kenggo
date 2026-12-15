"""Reconstruct admitted joint-calibration slots and replay their original receipts."""

from concurrent.futures import ProcessPoolExecutor
import math
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path

from kenggo.rank_gap_study import ACTIVE
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_schedule import make_slots


def technical_slots(frozen):
    arms = ["raw", "direct_strong", "graduated", "legacy"]
    slots = make_slots(frozen, "probe", arms, 2)
    checks = {(1, "sl", "12k", "raw"), (1, "self", "2k-1k", "legacy"),
              (2, "sl", "1k", "direct_strong"), (2, "self", "12k-11k", "graduated")}
    result = [s for s in slots if (s["opening"], s["panel"], s["edge"], s["method"]) in checks]
    if len(result) != 8:
        raise ValueError("Incomplete technical probe")
    return result


def slots_for(frozen, spec):
    if spec["stage"] == "probe":
        return technical_slots(frozen)
    return make_slots(frozen, spec["stage"], spec["methods"], spec["pairs"], offset=spec["offset"])


def admit(run, frozen, pin, name, spec):
    slots = slots_for(frozen, spec)
    create(run / "schedules" / (name + ".json"),
           {"freeze_sha256": pin, "name": name, **spec, "slots": [s["id"] for s in slots]})
    return slots


def admitted(run, frozen, pin):
    ids, result = set(), []
    for path in sorted((run / "schedules").glob("*.json")):
        spec = read(path)
        slots = slots_for(frozen, spec)
        keys = [s["id"] for s in slots]
        if (spec["freeze_sha256"] != pin or spec["name"] != path.stem or spec["slots"] != keys
                or ids.intersection(keys) or len(set(keys)) != len(keys)):
            raise ValueError("Admission differs from the frozen schedule")
        result.extend(slots)
        ids.update(keys)
    return result


def init_checker():
    global checker
    from kyu_gpu_engine import gpu_referee
    checker = gpu_referee()
    Finalize(None, checker.close, exitpriority=10)


def verify_one(item):
    from kyu_joint_game import verify_joint_game
    run, pin, slot, sign, invocation = item
    directory = run / "games" / slot["id"]
    path = directory / "receipt.json"
    row = {"id": slot["id"], "outcome": "U", "verified": False, "reason": "not_started",
           "placement_ok": None, "worker_wall_s": None}
    if not directory.exists():
        return row
    if not path.exists():
        return dict(row, reason="attempt_without_final_receipt")
    if not sign:
        return dict(row, reason="missing_block_signature", receipt_sha256=fingerprint(path))
    try:
        receipt = verify_joint_game(run, slot, pin, sign, referee=checker)
        if receipt["invocation_id"] != invocation:
            raise ValueError("Receipt invocation differs from its dispatched block")
        duration = receipt["wall_s"]
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Invalid original game duration")
        row.update(verified=receipt["verified"], outcome=receipt["result"] if receipt["verified"] else "U",
                   reason=receipt["reason"], plies=receipt["plies"], placement_ok=bool(receipt["identity"]),
                   worker_wall_s=duration, receipt_sha256=sign, sgf_sha256=receipt["artifacts"].get("match.sgf"))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        row.update(reason="evidence_verification_error", error=f"{type(exc).__name__}: {exc}", receipt_sha256=sign)
    if checker.analysis is not None:
        raise RuntimeError("Offline replay unexpectedly opened a neural engine")
    return row


def signatures(batch, slots):
    expected = [s["id"] for s in slots]
    if ([r["id"] for r in batch["rows"]] != expected or set(map(int, batch["batch_histogram"])) != {1}
            or batch["worker_affinities"] != [list(ACTIVE.cpus)] * min(ACTIVE.workers, len(slots))):
        raise ValueError("Pool returned a different schedule, affinity or dispatch size")
    return {r["id"]: r["receipt_sha256"] for r in batch["rows"]}


def replay_block(run, pin, slots, folder):
    plan = read(folder / "plan.json")
    if plan["slots"] != [s["id"] for s in slots] or plan["freeze_sha256"] != pin:
        raise ValueError("Block plan differs from the frozen slots")
    done = folder / "done.json"
    signed = {}
    if done.is_file():
        archive = read(done)
        if archive["plan_sha256"] != fingerprint(folder / "plan.json"):
            raise ValueError("Results refer to a different block plan")
        signed = signatures(archive["execution"], slots)
    items = [(run, pin, s, signed.get(s["id"]), plan["invocation"]) for s in slots]
    with ProcessPoolExecutor(max_workers=min(4, len(items)), mp_context=get_context("spawn"),
                             initializer=init_checker) as pool:
        return list(pool.map(verify_one, items, chunksize=1))


def reduce_all(run, frozen, pin, *, replay=False):
    slots = admitted(run, frozen, pin)
    catalog = {s["id"]: s for s in slots}
    dispatched, by_id = set(), {}
    for path in sorted((run / "blocks").glob("*/plan.json")):
        plan = read(path)
        keys = plan["slots"]
        admission = run / "schedules" / (plan["admission"] + ".json")
        spec = read(admission, plan["admission_sha256"])
        begin = plan["offset_in_admission"]
        size = frozen["protocol"]["block_size"]
        if type(begin) is not int or begin < 0 or begin % size or keys != spec["slots"][begin:begin+size] or not keys:
            raise ValueError("Dispatch differs from its assigned part of the admitted schedule")
        inv = read(run / "invocations" / (plan["invocation"] + ".json"))
        if (inv["freeze_sha256"] != pin or plan["freeze_sha256"] != pin
                or len(set(keys)) != len(keys) or set(keys)-catalog.keys() or dispatched.intersection(keys)):
            raise ValueError("Invalid or repeated dispatched game")
        dispatched.update(keys)
        segment = [catalog[k] for k in keys]
        saved = path.with_name("verified.json")
        if replay or not saved.exists():
            rows = replay_block(run, pin, segment, path.parent)
        else:
            data = read(saved)
            if (data["freeze_sha256"] != pin or data["plan_sha256"] != fingerprint(path)
                    or data["done_sha256"] != fingerprint(path.with_name("done.json"))):
                raise ValueError("Verification receipt does not match its original block")
            rows = data["rows"]
        if [r["id"] for r in rows] != keys:
            raise ValueError("Verification returned different slot identities")
        by_id.update((r["id"], r) for r in rows)
    if {d.name for d in (run / "games").glob("*")} - dispatched:
        raise ValueError("An attempted game has no frozen dispatch")
    return slots, by_id
