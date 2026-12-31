"""Run fresh color pairs among all twelve participants at each private level."""

from itertools import combinations, product
import argparse
import json
import os
import random

from kenggo.checkpoints import file_hash, json_hash, save_json
from kyu_cross_rank_runtime import read, remaining
from tools import persona_matches as design
from tools import run_persona_matches as runner

RUN = design.ROOT / "runs/e3-persona-round-robin-2026-12-30"
RELEASE = design.ROOT / "runs/e3-persona-refine-2026-12-27/published"
REPORT = "bf90af3774efd3e6b7fa0afc9e009a7915b6b42a274b2cadac32b31a952611b1"
SITE = "2487132fbdecb38bd331becf5a1d5deb11caf2d12d73a2d208f3ca9146600aef"
PLAN = "plan/e3_persona_round_robin_v1.md"
CUTOFF = "2026-12-31T10:30:00Z"
ROUNDS = range(1, 9)
PLAYERS = (*design.LETTERS, "original", "human")
PAIRS = tuple(combinations(PLAYERS, 2))


def release():
    players = read(RELEASE / "scores.json", REPORT)["players"]
    site = RELEASE / "game/site/index.html"
    if file_hash(site) != SITE or set(players) != set(design.BASE):
        raise ValueError("Changed private release")
    data = site.read_bytes().split(b'<script type="application/json" id="assets">', 1)[1]
    pack = json.loads(data.split(b"</script>", 1)[0])["profiles"]
    if not pack["joint"] or pack["id"] != runner.gpu.PROFILES:
        raise ValueError("Wrong personality model")
    settings = {}
    for key in design.BASE:
        card = pack["ranks"][key[:-1]][key[-1]]["card"]
        row = players[key]
        if (card != row["card"] or card["matched"] != row["attempts"][row["source"]]["mix"]
                or row["standard"] != design.BASE[key]):
            raise ValueError("Deployed mix differs from selected rates")
        settings[key] = card["matched"]
    return settings


def pair(rank, first, second, n, settings):
    if (first, second) not in PAIRS or rank not in design.RANKS or n not in ROUNDS:
        raise ValueError("Unexpected participants or round")
    if first != "original":
        yield from design.pair("robin", rank, first, second, n, settings)
        return
    # The earlier schedule only allowed a named player in the first seat.
    key = f"robin-{rank}-original-human-{n:03}"
    order = "BW" if design.seed(key, "order") % 2 else "WB"
    for color, other in (order, order[::-1]):
        players = {color: first, other: second}
        yield dict(id=key + "-" + color, pair=key, stage="robin", rank=rank, players=players,
                   stronger_color=color, opening_actions=[], ranks=dict.fromkeys(players, rank),
                   arms={color: "mixture", other: "human"},
                   seeds={c: design.seed(key, p) for c, p in players.items()},
                   recipes={c: design.recipe(rank, p, settings) for c, p in players.items()})


def schedule(n, settings):
    order = list(product(design.RANKS, PAIRS))
    random.Random(design.seed("robin-order", n)).shuffle(order)
    return [s for rank, (a, b) in order for s in pair(rank, a, b, n, settings)]


def freeze(n, slots, settings):
    lock = runner.freeze(f"round-{n}", slots, settings)
    for name in (PLAN, "tools/persona_robin.py", "tools/persona_calibration.py"):
        lock["code"][name] = file_hash(name)
    return dict(lock, cutoff=CUTOFF, report=REPORT, site=SITE)


def prior_seeds():
    older = design.RUN / "matches"
    folders = [older / "screen", older / "holdout",
               *[RELEASE.parent / name for name in ("scan", "check", "repair1")]]
    return {seed for root in folders for s in read(root / "slots.json") for seed in s["seeds"].values()}


def manifest():
    settings = release()
    used = prior_seeds()
    pins = {}
    for n in ROUNDS:
        slots = schedule(n, settings)
        seeds = {seed for s in slots for seed in s["seeds"].values()}
        if len(slots) != 1584 or len(seeds) != len(slots) or used & seeds:
            raise ValueError("Invalid count or repeated stream")
        used.update(seeds)
        pins[str(n)] = json_hash(freeze(n, slots, settings))
    return dict(settings=settings, rounds=pins, cutoff=CUTOFF)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pin")
    p.add_argument("--start", type=int, choices=ROUNDS, default=1)
    args = p.parse_args()
    os.umask(0o077)
    record = manifest()
    path = RUN / "schedule.json"
    if not args.pin:
        RUN.mkdir(exist_ok=True)
        print(save_json(path, record))
        return
    if (runner.ACTIVE != runner.TEN or sorted(os.sched_getaffinity(0)) != list(runner.TEN.cpus)
            or not os.environ.get("INVOCATION_ID") or read(path, args.pin) != record):
        raise RuntimeError("Use the scheduled ten-core GPU service")
    settings = record["settings"]
    for n in ROUNDS:
        if n < args.start:
            continue
        if remaining(CUTOFF) < 4.5 * 1584 + 120:
            raise TimeoutError("Insufficient time for a complete round")
        slots = schedule(n, settings)

        def lock():
            value = freeze(n, slots, settings)
            if json_hash(value) != record["rounds"][str(n)] or file_hash(path) != args.pin:
                raise ValueError("Round inputs changed")
            return value

        runner.execute(RUN / f"round-{n}", slots, lock)


if __name__ == "__main__":
    main()
