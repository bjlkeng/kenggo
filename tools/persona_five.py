"""Freeze paired calibration games for the five same-level score misses."""

import argparse
from collections import Counter
import os
import random
import subprocess
import sys
import time

from kenggo.checkpoints import file_hash, json_hash, save_json
from kyu_cross_rank_runtime import read, remaining, clock_identity
from tools import persona_calibration as calibration
from tools import persona_matches as d
from tools import persona_robin as prior
from tools import run_persona_matches as runner

RUN = d.ROOT / "runs/e3-persona-five-2026-12-31"
CUTOFF = "2027-01-01T12:20:00Z"
TARGETS = ("12kJ", "8kA", "8kI", "7kJ", "6kC")
STAGES = ("screen", "check", "repair1", "repair2")
SCORES = prior.RUN / "published/summary.json"
TALLY = "fe4489519d30205c62ccef41337c5041d1c5f4c709d0612d42ecff914e058704"
PLAN = "plan/e3_persona_five_v1.md"
BATCH = 252


def baseline():
    base = prior.release()
    players = read(SCORES, TALLY)["players"]
    outside = set()
    for k in base:
        p = players[k[:-1]][k[-1]]
        score = p["score"]
        if p["mix"] != base[k] or score["n"] != 176:
            raise ValueError("Player mix or previous field differs")
        if score["low"] > .6 or score["high"] < .4:
            outside.add(k)
    if outside != set(TARGETS):
        raise ValueError("Incorrect five targets")
    return base


def screen(base):
    options = {}
    for n, label in enumerate(("old", "small", "large")):
        options[label] = {k: d.shift(base[k], n * (-50 if k == "8kA" else 40)) for k in TARGETS}
    return dict(stage="screen", options=options, active=list(TARGETS), peer=6, anchor=24)


def choice(stage, selected, base, active=TARGETS):
    if stage not in STAGES[1:] or set(selected) != set(TARGETS):
        raise ValueError("Invalid stage or lineup")
    options = dict(selected=selected)
    if stage == "check":
        options["old"] = {k: base[k] for k in TARGETS}
    return dict(stage=stage, active=list(active), options=options, peer=28, anchor=160 if stage == "check" else 150)


def panel(active):
    for rank in d.RANKS:
        for first, second in prior.PAIRS:
            if rank + first in active or rank + second in active:
                yield rank, first, second


def schedule(plan, base):
    stage, options, active = plan["stage"], plan["options"], plan["active"]
    if not active or not set(active) <= set(TARGETS):
        raise ValueError("Unknown target")
    if stage == "screen":
        expected = screen(base)
    else:
        expected = choice(stage, options["selected"], base, active if stage.startswith("repair") else TARGETS)
    if any(plan[k] != val for k, val in expected.items()):
        raise ValueError("Stage design changed")
    for lineup in options.values():
        for who, mix in lineup.items():
            if mix != d.shift(base[who], mix[2] - base[who][2]) or mix[3] != base[who][3]:
                raise ValueError("Only exchange greedy and five-candidate probability")
    settings = {k: {**base, **v} for k, v in options.items()}
    slots = []
    for n in range(plan["anchor"]):
        order = list(panel(active))
        random.Random(d.seed("five", stage, n)).shuffle(order)
        for rank, first, second in order:
            ref = second in d.ANCHORS
            if not ref and n >= plan["peer"]:
                continue
            variants = sorted(options)
            if stage == "check" and (n >= (60 if ref else 12) or all(
                    settings["selected"].get(rank + c) == base.get(rank + c) for c in (first, second))):
                variants.remove("old")
            start = n % len(variants)
            for v in variants[start:] + variants[:start]:
                for s in d.pair("five-" + stage, rank, first, second, n, settings[v]):
                    slots.append(dict(s, id=s["id"] + "-" + v, variant=v, repeat=n))
    return slots


def freeze(plan, batch, slots):
    lock = runner.freeze(f"{plan['stage']}-{batch:03}", slots, plan["options"])
    for name in (PLAN, "tools/persona_five.py", "tools/persona_robin.py", "tools/persona_calibration.py"):
        lock["code"][name] = file_hash(name)
    return dict(lock, report=TALLY, release=prior.REPORT, site=prior.SITE, cutoff=CUTOFF, choice=json_hash(plan))


def batches(slots):
    for start in range(0, len(slots), BATCH):
        yield start // BATCH, slots[start:start + BATCH]


def prior_streams(stage):
    streams = prior.prior_seeds()
    for n in prior.ROUNDS:
        streams.update(k for s in read(prior.RUN / f"round-{n}/slots.json") for k in s["seeds"].values())
    for name in STAGES[:STAGES.index(stage)]:
        streams.update(k for s in read(RUN / name / "schedule.json") for k in s["seeds"].values())
    return streams


def prepare(plan):
    stage = plan["stage"]
    slots = schedule(plan, baseline())
    stream = {k for s in slots for k in s["seeds"].values()}
    if len(stream) != 2 * len({s["pair"] for s in slots}) or stream & prior_streams(stage):
        raise ValueError("Reused random stream")
    if len({s["id"] for s in slots}) != len(slots) or len(slots) % 2:
        raise ValueError("Duplicate or incomplete assignments")
    root = RUN / stage
    root.mkdir(parents=True)
    locks = [json_hash(freeze(plan, i, group)) for i, group in batches(slots)]
    return save_json(root / "plan.json", dict(choice=plan, locks=locks, n=len(slots), created=clock_identity(),
                                              schedule=save_json(root / "schedule.json", slots)))


def inputs(stage, pin):
    root = RUN / stage
    record = read(root / "plan.json", pin)
    plan = record["choice"]
    slots = read(root / "schedule.json", record["schedule"])
    if (stage != plan["stage"] or schedule(plan, baseline()) != slots or len(slots) != record["n"]
            or [json_hash(freeze(plan, i, group)) for i, group in batches(slots)] != record["locks"]):
        raise ValueError("Calibration inputs changed")
    return root, plan, slots


def verify(stage, pin, digest):
    root, plan, slots = inputs(stage, pin)
    result = read(root / "complete.json", digest)
    rows = {}
    for i, group in batches(slots):
        folder = root / f"batch-{i:03}"
        done = read(folder / "complete.json", result["parts"][i])
        lock = freeze(plan, i, group)
        if done["pin"] != json_hash(lock):
            raise ValueError("Wrong batch lock")
        rows.update(calibration.verified_records(folder, group, lock, done))
    if (result["plan"] != pin or len(rows) != len(slots) or len(result["parts"]) != len(read(root / "plan.json")["locks"])
            or result["counts"] != Counter(r["outcome"] for r in rows.values())):
        raise ValueError("Missing game evidence")
    return plan, slots, rows


def run(stage, pin, batch):
    start = time.monotonic()
    if (runner.ACTIVE != runner.TEN or sorted(os.sched_getaffinity(0)) != list(runner.TEN.cpus)
            or not os.environ.get("INVOCATION_ID") or os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0"):
        raise RuntimeError("Use the ten-core GPU service with standard CUDA calls")
    root, plan, slots = inputs(stage, pin)
    if batch is not None:
        group = dict(batches(slots))[batch]
        runner.execute(root / f"batch-{batch:03}", group, lambda: freeze(plan, batch, group))
        return
    parts, counts = [], Counter()
    for i, group in batches(slots):
        folder = root / f"batch-{i:03}"
        if folder.exists():
            raise ValueError("Existing assignment directory")
        if remaining(CUTOFF) < 5 * len(group) + 90:
            raise TimeoutError("Insufficient time for another batch")
        subprocess.run([sys.executable, "-B", "-u", "-m", "tools.persona_five", stage, pin,
                        "--batch", str(i)], check=True)
        digest = file_hash(folder / "complete.json")
        summary = read(folder / "complete.json", digest)
        if summary["pin"] != json_hash(freeze(plan, i, group)):
            raise ValueError("Completed batch changed")
        parts.append(digest)
        counts.update(summary["counts"])
        print("completed", i, sum(counts.values()), clock_identity()["utc"], flush=True)
    print(save_json(root / "complete.json", dict(plan=pin, parts=parts, counts=counts,
                                                 seconds=time.monotonic() - start, **clock_identity())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("pin", nargs="?")
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    os.umask(0o077)
    if args.pin:
        run(args.stage, args.pin, args.batch)
    elif args.stage == "screen" and args.batch is None:
        print(prepare(screen(baseline())))
    else:
        parser.error("Supply a frozen plan digest")
