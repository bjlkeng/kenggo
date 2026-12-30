"""Account for the interrupted first check without repeating any game."""

import argparse
from collections import Counter
from datetime import datetime
import os

from kenggo.checkpoints import file_hash, json_hash, save_json
from tools import persona_refine as r
from tools import persona_resume as restart

OLD = restart.ORIGINAL
PARTIAL = OLD / f"block-{restart.SEALED:05}"
REPLAY = restart.STOP / "replayed.json"


def part_plan(slots):
    plan = r.read(PARTIAL / "plan.json")
    block = slots[restart.SEALED:restart.SEALED + r.runner.BLOCK]
    if (plan["slots"] != [s["id"] for s in block] or plan["pin"] != restart.FREEZE
            or plan["offset"] != restart.SEALED or plan["invocation"] != r.read(OLD / "preflight.json")["invocation"]):
        raise ValueError("Wrong interrupted block")
    return plan


def unconfirmed(slot, invocation):
    key = slot["id"]
    folder = OLD / "games" / key
    attempt = r.read(folder / "attempt.json")
    if (attempt["slot"] != slot or attempt["slot_sha256"] != json_hash(slot) or attempt["id"] != key
            or attempt["freeze_sha256"] != restart.FREEZE or attempt["invocation_id"] != invocation):
        raise ValueError("Interrupted attempt differs from the schedule")
    path = folder / "receipt.json"
    result = dict(id=key, outcome="U", status="fault", verified=False, reason="interrupted_without_receipt",
                  receipt=None, stats=None, plies=len((folder / "moves.jsonl").read_bytes().splitlines()))
    if path.exists():
        receipt = r.read(path)
        if (receipt["slot"] != slot or receipt["result"] != "U" or receipt["verified"]
                or receipt["attempt_sha256"] != file_hash(folder / "attempt.json")
                or receipt["plies"] != result["plies"] or receipt["reason"] != "cpu_budget_exhausted"):
            raise ValueError("Expected the unsigned referee fault")
        result.update(reason="unsigned_cpu_budget_exhausted", receipt=file_hash(path))
    return result


def replay_partial(slots):
    restart.check_attempts(slots)
    plan = part_plan(slots)
    rows = {}
    r.runner.begin_replay()
    for slot in slots[restart.SEALED:restart.START]:
        key = slot["id"]
        signature = PARTIAL / (key + ".json")
        if signature.exists():
            sign = r.read(signature)
            if sign["id"] != key or sign["plan"] != json_hash(plan) or sign["invocation"] != plan["invocation"]:
                raise ValueError("Wrong partial signature")
            rows[key] = r.runner.verify(OLD, slot, restart.FREEZE, sign)
        else:
            rows[key] = unconfirmed(slot, plan["invocation"])
    if sum(row["reason"] == "interrupted_without_receipt" for row in rows.values()) != 9:
        raise ValueError("Unexpected number of interrupted games")
    print(Counter(row["reason"] for row in rows.values()), save_json(REPLAY, rows), flush=True)


def checked_prefix(slots, replay_pin):
    hashes = restart.check_attempts(slots)
    lock = r.read(OLD / "freeze.json", restart.FREEZE)
    pre = r.read(OLD / "preflight.json")
    if (pre["freeze_sha256"] != restart.FREEZE or pre["references"] != 138 or pre["max_logit_error"] >= .001
            or pre["joint"] != lock["checkpoint"] or pre["table"] != lock["table"]
            or pre["profiles"] != lock["profiles"]):
        raise ValueError("Original preflight changed")
    results = {}
    for start in range(0, restart.SEALED + 1, r.runner.BLOCK):
        folder = OLD / f"block-{start:05}"
        segment = slots[start:min(start + r.runner.BLOCK, restart.START)]
        if start == restart.SEALED:
            plan = part_plan(slots)
            rows = r.read(REPLAY, replay_pin)
            batch = None
        else:
            seal = folder / "verified.json"
            data = r.read(seal, hashes[str(seal.relative_to(r.RUN))])
            plan = r.read(folder / "plan.json", data["plan"])
            batch = data["execution"]
            signs = r.analysis.signatures(batch, segment)
            if (plan["slots"] != [s["id"] for s in segment] or plan["offset"] != start
                    or plan["invocation"] != pre["invocation"] or plan["pin"] != restart.FREEZE
                    or sum(data["controllers"].values()) != batch["batch_histogram"]["1"]):
                raise ValueError("Invalid block in original prefix")
            rows = data["rows"]
        if rows.keys() != {s["id"] for s in segment}:
            raise ValueError("Missing prefix games")
        for slot in segment:
            key = slot["id"]
            row = rows[key]
            signature = folder / (key + ".json")
            if batch is None and not signature.exists():
                if row != unconfirmed(slot, pre["invocation"]):
                    raise ValueError("Unconfirmed game counted as a result")
                continue
            game = OLD / "games" / key
            sign = r.read(signature)
            receipt = r.read(game / "receipt.json", sign["receipt_sha256"])
            if (sign["id"] != key or sign["plan"] != json_hash(plan) or sign["invocation"] != pre["invocation"]
                    or batch and (signs[key] != row["receipt"] or sign["pid"] not in batch["worker_pids"])
                    or sign["receipt_sha256"] != row["receipt"] or sign["pid"] != receipt["pid"]
                    or receipt["slot"] != slot or receipt["invocation_id"] != pre["invocation"]
                    or receipt["freeze_sha256"] != restart.FREEZE or row["id"] != key
                    or receipt["result"] != row["outcome"] or (not row["verified"] and row["outcome"] != "U")
                    or any(row[k] != receipt[k] for k in ("status", "verified", "reason", "plies"))
                    or file_hash(game / "attempt.json") != receipt["attempt_sha256"]
                    or any(file_hash(game / f) != h for f, h in receipt["artifacts"].items())):
                raise ValueError(f"Changed prefix receipt for {key}")
        results.update(rows)
    return results


def combined(choice, continuation, replay_pin):
    slots = r.schedule(choice)
    tail = restart.REST
    lock = restart.inputs(slots, choice)
    done = r.read(tail / "complete.json", continuation)
    if done["pin"] != json_hash(lock) or {p.name for p in (tail / "games").iterdir()} != {
            s["id"] for s in slots[restart.START:]}:
        raise ValueError("Wrong restart inputs or duplicate games")
    prefix = checked_prefix(slots, replay_pin)
    rest = r.analysis.verified_records(tail, slots[restart.START:], lock, done)
    rows = prefix | rest
    if len(rows) != len(slots) or prefix.keys() & rest.keys():
        raise ValueError("Restart coverage mismatch")
    start = datetime.fromisoformat("2026-12-28T03:50:27+00:00")
    halt = datetime.fromisoformat("2026-12-28T16:15:19+00:00")
    preflight = r.read(tail / "preflight.json", done["preflight"])
    if not start < datetime.fromisoformat(r.read(OLD / "preflight.json")["utc"]) < halt < datetime.fromisoformat(preflight["utc"]):
        raise ValueError("Invalid restart timing")
    result = dict(utc=done["utc"], seconds=(halt - start).total_seconds() + done["seconds"],
                  pin=restart.FREEZE, preflight=file_hash(OLD / "preflight.json"), prefix=restart.EVIDENCE,
                  continuation=continuation, replayed=replay_pin, counts=Counter(x["outcome"] for x in rows.values()))
    return result, slots, rows


def verify(choice, done):
    result, slots, rows = combined(choice, done["continuation"], done["replayed"])
    if result != done:
        raise ValueError("Combined records differ")
    return slots, rows


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("replay", "check", "combine"))
    parser.add_argument("--replayed")
    parser.add_argument("--continuation")
    args = parser.parse_args()
    choice = r.read(r.RUN / "check.json", restart.CHOICE)
    if args.mode == "replay":
        replay_partial(r.schedule(choice))
    elif not args.replayed:
        parser.error("Provide the pinned native replay")
    elif args.mode == "check":
        print("prefix", len(checked_prefix(r.schedule(choice), args.replayed)))
    elif not args.continuation:
        parser.error("Provide the pinned continuation")
    else:
        result, _, _ = combined(choice, args.continuation, args.replayed)
        print(result, save_json(OLD / "complete.json", result))
