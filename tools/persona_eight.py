"""Freeze, run and check paired games for the private 50% field target."""

import argparse
from collections import Counter
import json
import os
import random
import subprocess
import sys
import time

from kenggo.checkpoints import file_hash, json_hash, save_json
from kyu_cross_rank_runtime import clock_identity, read, remaining
from tools import persona_five as five
from tools import persona_matches as d
from tools import run_persona_matches as runner

RUN = d.ROOT / "runs/e3-persona-eight-2027-01-01"
PLAN = "plan/e3_persona_eight_v1.md"
CUTOFF = "2027-01-02T02:50:00Z"
LAST = five.RUN / "published"
RELEASE = "e28f6c13b3d6c8bac67a954d190213beb5610ab3521822a65bdb6dddd8ca59f2"
PROBES = {"12kJ": -50, "10kC": 85, "9kE": -70, "9kG": -60, "8kI": -40, "7kB": 70, "6kF": 100, "3kI": 95}
TARGETS = tuple(PROBES)
STAGES = five.STAGES
CONTROL = dict(peer=8, anchor=24)


def previous(name):
    return read(LAST / name, read(LAST / "manifest.json", RELEASE)["files"][name])


def cards():
    return {k: v["card"] for k, v in previous("players.json")["players"].items()}


def baseline():
    profiles = cards()
    site = LAST / "game/site/index.html"
    if file_hash(site) != read(LAST / "manifest.json", RELEASE)["files"]["game/site/index.html"]:
        raise ValueError("Wrong previous release")
    data = site.read_bytes().split(b'<script type="application/json" id="assets">', 1)[1]
    pack = json.loads(data.split(b"</script>", 1)[0])["profiles"]
    if (set(profiles) != set(d.BASE) or pack["id"] != runner.gpu.PROFILES or not pack["joint"] or
            any(pack["ranks"][k[:-1]][k[-1]]["card"] != p for k, p in profiles.items())):
        raise ValueError("Wrong player cards")
    return {k: v["matched"] for k, v in profiles.items()}


def screen(base):
    old = {k: base[k] for k in TARGETS}
    probe = {k: d.shift(base[k], v) for k, v in PROBES.items()}
    return dict(stage="screen", active=list(TARGETS), options=dict(old=old, probe=probe), peer=8, anchor=20)


def choice(stage, selected, base, active):
    if stage not in STAGES[1:] or set(selected) != set(TARGETS):
        raise ValueError("Invalid check")
    options = dict(selected=selected)
    if stage == "check":
        options["old"] = {k: base[k] for k in TARGETS}
    return dict(stage=stage, active=list(active), options=options, peer=24, anchor=120)


def schedule(plan, base):
    stage, options, active = plan["stage"], plan["options"], plan["active"]
    if not active or not set(active) <= set(TARGETS):
        raise ValueError("Invalid players")
    expected = screen(base) if stage == "screen" else choice(
        stage, options["selected"], base, TARGETS if stage == "check" else active)
    if any(plan[k] != v for k, v in expected.items()):
        raise ValueError("Design mismatch")
    for lineup in options.values():
        for k, w in lineup.items():
            if w[3] != base[k][3] or w != d.shift(base[k], w[2] - base[k][2]):
                raise ValueError("Only change the top move and search five")
    settings = {label: {**base, **lineup} for label, lineup in options.items()}
    slots = []
    for i in range(plan["anchor"]):
        order = list(five.panel(active))
        random.Random(d.seed("eight", stage, i)).shuffle(order)
        for rank, a, b in order:
            kind = "anchor" if b in d.ANCHORS else "peer"
            if i >= plan[kind]:
                continue
            variants = sorted(options)
            if stage == "check" and (i >= CONTROL[kind] or all(
                    settings["selected"].get(rank + c) == base.get(rank + c) for c in (a, b))):
                variants.remove("old")
            if i % 2:
                variants.reverse()
            for label in variants:
                for slot in d.pair("eight-" + stage, rank, a, b, i, settings[label]):
                    slots.append(dict(slot, id=slot["id"] + "-" + label, variant=label, repeat=i))
    return slots


def freeze(plan, index, group):
    lock = runner.freeze(f"eight-{plan['stage']}-{index:03}", group, plan["options"])
    for path in (PLAN, "tools/persona_eight.py", "tools/persona_five.py", "tools/persona_robin.py",
                 "tools/persona_calibration.py"):
        lock["code"][path] = file_hash(path)
    return dict(lock, release=RELEASE, cutoff=CUTOFF, choice=json_hash(plan))


def locks(plan, slots):
    return [json_hash(freeze(plan, i, g)) for i, g in five.batches(slots)]


def prepare(plan):
    stage = plan["stage"]
    slots = schedule(plan, baseline())
    prior = five.prior_streams("screen")
    roots = [five.RUN / s for s in ("screen", "check")] + [RUN / s for s in STAGES[:STAGES.index(stage)]]
    for folder in roots:
        prior.update(v for s in read(folder / "schedule.json") for v in s["seeds"].values())
    streams = {v for s in slots for v in s["seeds"].values()}
    if len(streams) != 2 * len({s["pair"] for s in slots}) or streams & prior:
        raise ValueError("Duplicate streams")
    if len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Duplicate starts")
    root = RUN / stage
    root.mkdir(parents=True)
    record = dict(choice=plan, n=len(slots), locks=locks(plan, slots), created=clock_identity(),
                  schedule=save_json(root / "schedule.json", slots))
    return save_json(root / "plan.json", record)


def inputs(stage, pin):
    root = RUN / stage
    record = read(root / "plan.json", pin)
    plan = record["choice"]
    slots = read(root / "schedule.json", record["schedule"])
    if (stage != plan["stage"] or len(slots) != record["n"] or schedule(plan, baseline()) != slots
            or locks(plan, slots) != record["locks"]):
        raise ValueError("Schedule or code changed")
    return root, plan, slots


def verify(stage, digest):
    done = read(RUN / stage / "complete.json", digest)
    root, plan, slots = inputs(stage, done["plan"])
    rows = {}
    for i, group in five.batches(slots):
        path = root / f"batch-{i:03}"
        part = read(path / "complete.json", done["parts"][i])
        lock = freeze(plan, i, group)
        if part["pin"] != json_hash(lock):
            raise ValueError("Wrong batch")
        rows.update(five.calibration.verified_records(path, group, lock, part))
    if (len(done["parts"]) != len(locks(plan, slots)) or len(rows) != len(slots)
            or done["counts"] != Counter(row["outcome"] for row in rows.values())):
        raise ValueError("Incomplete verification")
    return dict(plan=plan, slots=slots, rows=rows, seconds=done["seconds"], digest=digest)


def run(stage, pin, batch):
    start = time.monotonic()
    if (runner.ACTIVE != runner.TEN or sorted(os.sched_getaffinity(0)) != list(runner.TEN.cpus)
            or not os.environ.get("INVOCATION_ID") or os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0"):
        raise RuntimeError("Use the ten-core GPU service")
    root, plan, slots = inputs(stage, pin)
    if batch is not None:
        group = dict(five.batches(slots))[batch]
        runner.execute(root / f"batch-{batch:03}", group, lambda: freeze(plan, batch, group))
        return
    parts, counts = [], Counter()
    for i, group in five.batches(slots):
        path = root / f"batch-{i:03}"
        if path.exists() or remaining(CUTOFF) < 5 * len(group) + 90:
            raise RuntimeError("Existing assignment or insufficient time")
        subprocess.run([sys.executable, "-B", "-u", "-m", "tools.persona_eight", stage, pin,
                        "--batch", str(i)], check=True)
        digest = file_hash(path / "complete.json")
        part = read(path / "complete.json", digest)
        if part["pin"] != json_hash(freeze(plan, i, group)):
            raise ValueError("Batch changed")
        parts.append(digest)
        counts.update(part["counts"])
        print("completed", i, counts.total(), clock_identity()["utc"], flush=True)
    print(save_json(root / "complete.json", dict(plan=pin, parts=parts, counts=counts,
                                                 seconds=time.monotonic() - start, **clock_identity())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("pin", nargs="?")
    p.add_argument("--batch", type=int)
    args = p.parse_args()
    os.umask(0o077)
    if args.pin:
        run(args.stage, args.pin, args.batch)
    elif args.stage == "screen" and args.batch is None:
        print(prepare(screen(baseline())))
    else:
        p.error("Supply the frozen plan digest")
