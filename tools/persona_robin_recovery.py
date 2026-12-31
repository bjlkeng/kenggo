"""Preserve every attempt after the round-six CUDA interruption."""

import argparse
from collections import Counter
from datetime import datetime
import os

from kenggo.checkpoints import file_hash, json_hash, save_json
from kyu_cross_rank_runtime import read
from tools import persona_calibration as calibration
from tools import persona_robin as t

STOP = t.RUN / "interruption"
PLAN = "plan/e3_persona_round_robin_recovery_v3.md"
SECOND_PLAN = "plan/e3_persona_round_robin_recovery_v2.md"
FIRST_PLAN = "plan/e3_persona_round_robin_recovery_v1.md"
FIRST = "f91feb30841724fd17aa6af9e44330f2716c50a0ba973b8c7362e057c87c18bc"
SECOND = "7ffa2f9a1518902b71e04de7c7732bae38c4788492d0caa9b14ec54d11c1f106"
EVIDENCE = "95feacf33c156b750a113ef76e092532c60da71c9e350d0c7df1f1011f790668"
MORE = "f75d509c99387aa45e21482ab87e7b5da841142050de7bd2e09a273dfc37729b"
THIRD = "67c4503eec489a6223e0aa339390e5064eb752e07cae198b876ce990637ae644"
LAST = "57b8b6e54369855948ce0dac5d8fc4dc62499be27a35290b741cb503371428fa"
SEGMENTS = (
    (t.RUN / "round-6", 0, 510, FIRST, EVIDENCE, {499, *range(501, 510)}),
    (t.RUN / "remaining-6", 510, 1000, SECOND, MORE, set(range(480, 490))),
    (t.RUN / "last-6a", 1000, 1050, THIRD, LAST, set(range(40, 50))),
)
FINISH = ((t.RUN / "finish-6a", 1050, 1292), (t.RUN / "finish-6b", 1292, 1584))
REPLAYS = (STOP / "replayed.json", STOP / "replayed2.json", STOP / "replayed3.json")


def game_root(n, key):
    if n != 6:
        return t.RUN / f"round-{n}"
    found = [root for root, *_ in (*SEGMENTS, *FINISH) if (root / "games" / key).is_dir()]
    if len(found) != 1:
        raise ValueError("Missing or repeated round-six game")
    return found[0]


def original(index, slots):
    root, start, end, pin, digest, _ = SEGMENTS[index]
    slots = slots[start:1292] if index == 2 else slots[start:]
    block = root / "block-00000"
    files = read(STOP / ("files.json", "second.json", "third.json")[index], digest)
    if (any(file_hash(t.RUN / f) != h for f, h in files.items())
            or {d.name for d in (root / "games").iterdir()} != {s["id"] for s in slots[:end - start]}
            or file_hash(root / "slots.json") != json_hash(slots)):
        raise ValueError("Changed interrupted files or ambiguous restart boundary")
    pre = read(root / "preflight.json")
    lock = read(root / "freeze.json", pin)
    plan = read(block / "plan.json")
    if (pre["freeze_sha256"] != pin or pre["references"] != 138 or pre["max_logit_error"] >= .001
            or pre["joint"] != lock["checkpoint"] or pre["table"] != lock["table"]
            or pre["profiles"] != lock["profiles"] or plan["pin"] != pin
            or plan["invocation"] != pre["invocation"] or plan["offset"] != 0
            or plan["slots"] != [s["id"] for s in slots[:t.runner.BLOCK]]):
        raise ValueError("Wrong interrupted plan or GPU evidence")
    return plan


def prefix(index, slots, replay=None):
    root, start, end, pin, _, unsigned = SEGMENTS[index]
    block = root / "block-00000"
    plan = original(index, slots)
    rows = {}
    if replay is None:
        t.runner.begin_replay()
    for i, s in enumerate(slots[start:end]):
        key = s["id"]
        folder = root / "games" / key
        attempt = read(folder / "attempt.json")
        if (attempt["slot"] != s or attempt["id"] != key or attempt["slot_sha256"] != json_hash(s)
                or attempt["freeze_sha256"] != pin or attempt["invocation_id"] != plan["invocation"]):
            raise ValueError("Invalid interrupted attempt")
        sig = block / (key + ".json")
        if i in unsigned:
            receipt_present = (folder / "receipt.json").exists()
            if sig.exists() or receipt_present != (index == 2 and i == 41):
                raise ValueError("Unexpected signature or receipt")
            rows[key] = dict(id=key, outcome="U", verified=False, status="fault", stats=None, receipt=None,
                             reason="unsigned_receipt" if receipt_present else "interrupted_without_receipt",
                             plies=len((folder / "moves.jsonl").read_bytes().splitlines()))
            continue
        sign = read(sig)
        receipt = read(folder / "receipt.json", sign["receipt_sha256"])
        if (sign["id"] != key or sign["plan"] != json_hash(plan) or sign["invocation"] != plan["invocation"]
                or receipt["pid"] != sign["pid"] or receipt["invocation_id"] != plan["invocation"]
                or receipt["slot"] != s or receipt["freeze_sha256"] != pin):
            raise ValueError("Invalid interrupted signature")
        row = replay[key] if replay is not None else t.runner.verify(root, s, pin, sign)
        if (row["id"] != key or row["receipt"] != sign["receipt_sha256"] or row["outcome"] != receipt["result"]
                or any(row[k] != receipt[k] for k in ("status", "verified", "plies", "reason"))
                or (not row["verified"] and row["outcome"] != "U")):
            raise ValueError("Interrupted receipt changed")
        rows[key] = row
    if replay is not None and rows != replay:
        raise ValueError("Changed prefix or unsigned result")
    return rows


def freeze(index, slots, settings):
    lock = t.freeze(6, slots, settings)
    if json_hash(lock) != FIRST:
        raise ValueError("Changed original round")
    lock["code"].update({FIRST_PLAN: file_hash(FIRST_PLAN),
                         "tools/persona_robin_recovery.py": file_hash(STOP / "persona_robin_recovery.py")})
    rest = slots[510:]
    continuation = dict(lock, stage="remaining-6", size=len(rest), schedule=json_hash(rest),
                        prefix=EVIDENCE, original=FIRST, skipped=510)
    if json_hash(continuation) != SECOND:
        raise ValueError("Changed first continuation")
    lock["code"].update({SECOND_PLAN: file_hash(SECOND_PLAN),
                         "tools/persona_robin_recovery.py": file_hash(STOP / "v2-persona_robin_recovery.py")})
    sync = dict(lock, stage="last-6a", size=292, schedule=json_hash(slots[1000:1292]),
                attempts=[EVIDENCE, MORE], original=FIRST, prior=SECOND, start=1000, blocking=True)
    if json_hash(sync) != THIRD:
        raise ValueError("Changed synchronous assignments")
    root, start, end = FINISH[index]
    lock["code"].update({PLAN: file_hash(PLAN), "tools/persona_robin_recovery.py": file_hash(__file__)})
    return dict(lock, stage=root.name, size=end - start, schedule=json_hash(slots[start:end]),
                attempts=[EVIDENCE, MORE, LAST], original=FIRST, prior=THIRD, start=start, blocking=False)


def pins():
    return [file_hash(path) for path in (*REPLAYS, *(root / "complete.json" for root, _, _ in FINISH))]


def combined(slots, settings, hashes):
    if hashes != pins():
        raise ValueError("Changed round-six results")
    rows = {}
    for i, path in enumerate(REPLAYS):
        rows.update(prefix(i, slots, read(path, hashes[i])))
    previous = read(t.RUN / "round-5/complete.json", "0804ea7ad1e92f177fe34b9f20b15147718064ac9ae624ab60acd48b9aeb90a2")
    periods = [(previous["utc"], "2026-12-31T00:17:46+00:00"),
               ("2026-12-31T04:28:01+00:00", "2026-12-31T05:05:56+00:00"),
               ("2026-12-31T05:07:58+00:00", "2026-12-31T05:26:52+00:00")]
    seconds = 0
    for (begin, halt), (root, *_) in zip(periods, SEGMENTS, strict=True):
        start, stop = map(datetime.fromisoformat, (begin, halt))
        if not start < datetime.fromisoformat(read(root / "preflight.json")["utc"]) < stop:
            raise ValueError("Incorrect interruption times")
        seconds += (stop - start).total_seconds()
    for i, (root, lo, hi) in enumerate(FINISH):
        lock = freeze(i, slots, settings)
        done = read(root / "complete.json", hashes[len(REPLAYS) + i])
        assigned = slots[lo:hi]
        if (done["pin"] != json_hash(lock)
                or {p.name for p in (root / "games").iterdir()} != {s["id"] for s in assigned}
                or datetime.fromisoformat(read(root / "preflight.json", done["preflight"])["utc"]) <= stop):
            raise ValueError("Wrong restart or duplicate attempts")
        rows.update(calibration.verified_records(root, assigned, lock, done))
        seconds += done["seconds"]
        stop = datetime.fromisoformat(done["utc"])
    if set(rows) != {s["id"] for s in slots} or len(rows) != 1584:
        raise ValueError("Missing or duplicate assignment")
    summary = dict(pin=FIRST, evidence=[EVIDENCE, MORE, LAST], hashes=hashes, utc=done["utc"], seconds=seconds,
                   counts=Counter(row["outcome"] for row in rows.values()))
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("replay", "part-a", "part-b", "combine"))
    args = parser.parse_args()
    os.umask(0o077)
    settings = t.release()
    slots = t.schedule(6, settings)
    freeze(0, slots, settings)
    if args.mode == "replay":
        print(save_json(REPLAYS[2], prefix(2, slots)))
    elif args.mode.startswith("part-"):
        index = int(args.mode == "part-b")
        root, lo, hi = FINISH[index]
        for i in range(len(SEGMENTS)):
            original(i, slots)
        if index and not (FINISH[0][0] / "complete.json").exists():
            raise ValueError("Finish part A first")
        if (not os.environ.get("INVOCATION_ID") or sorted(os.sched_getaffinity(0)) != list(t.runner.TEN.cpus)
                or t.runner.ACTIVE != t.runner.TEN or t.remaining(t.CUTOFF) < 4.5 * (hi - lo) + 120
                or os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0"):
            raise RuntimeError("Use the original service settings with sufficient time")
        t.runner.execute(root, slots[lo:hi], lambda: freeze(index, slots, settings))
    else:
        summary, _ = combined(slots, settings, pins())
        print(save_json(STOP / "complete.json", summary))


if __name__ == "__main__":
    main()
