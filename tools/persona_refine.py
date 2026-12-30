"""Target the reference misses from the first private personality study."""

import argparse
from collections import Counter
from itertools import product
import os
import random
from statistics import mean

from kenggo.checkpoints import file_hash, json_hash, save_json
from kyu_cross_rank_runtime import read, remaining
from tools import persona_calibration as analysis
from tools import persona_matches as design
from tools import run_persona_matches as runner

RUN = design.ROOT / "runs/e3-persona-refine-2026-12-27"
BASELINE = design.RUN / "release/scores.json"
BASELINE_SHA = "e7cae42c39540763acf623ae5a50c31cf20fb2b3d4f76775fcb343749b18a46e"
CUTOFF = "2026-12-30T14:15:00Z"
STAGES = ("scan", "check", "repair1", "repair2")
PLAN = "plan/e3_persona_refine_v2.md"


def passed(cell):
    return (.4 <= cell["low"] <= cell["high"] <= .6
            and cell["faults"] <= .05 * cell["n"] and cell["counts"].get("U", 0) <= .20 * cell["n"])


def prior():
    old = read(BASELINE, BASELINE_SHA)
    players = old["players"]
    misses = [k for k in design.BASE
              if not all(passed(players[k]["panels"][a]["locked"]) for a in design.ANCHORS)]
    if set(players) != set(design.BASE) or len(misses) != 34:
        raise ValueError("Wrong personality cohort")
    return players, misses


def history(player, opponent):
    panel = player["panels"][opponent]
    for label in ("screen", "standard", "locked"):
        if label == "locked" and player["locked"] == player["standard"]:
            continue
        yield player["locked" if label == "locked" else "standard"], panel[label]


def coordinates(weights):
    return weights[2] + weights[3], weights[0]


def recipe(who, search, sample):
    """Take probability from the preferred candidate width first when reducing search."""
    if not (0 <= search and 0 <= sample and search + sample <= 1000):
        raise ValueError("Illegal rate")
    _, _, five, eight = design.BASE[who]
    if int(who[:-2]) <= 3:
        five = min(five, search)
        eight = search - five
    else:
        eight = min(eight, search)
        five = search - eight
    return [sample, 1000 - search - sample, five, eight]


def midpoint(cell):
    return .5 * (cell["low"] + cell["high"])


def aim(who, players):
    search, _ = coordinates(design.BASE[who])
    estimates = []
    for anchor in design.ANCHORS:
        peers = [panel for key, p in players.items() if key[:-1] == who[:-1] and key != who
                 for panel in [p["panels"][anchor]]]
        baseline = mean((40 * midpoint(q["screen"]) + 96 * midpoint(q["standard"])) / 136 for q in peers)
        total, n = 40 * baseline, 40
        for weights, cell in history(players[who], anchor):
            delta = coordinates(weights)[0] - search
            total += cell["n"] * (midpoint(cell) - 1.1 * delta / 1000)
            n += cell["n"]
        estimates.append(total / n)
    return round(search + 1000 * (.5 - mean(estimates)) / 1.1)


def probes(who, players):
    center = aim(who, players)
    raw = design.BASE[who][0]

    def near(target):
        if target < 0:
            return recipe(who, 0, min(480, raw + round(-1.7 * target)))
        return recipe(who, min(1000 - raw, target), raw)

    low, high = near(center - 65), near(center + 65)
    sample = min(460, raw + 140 + max(0, -center))
    search = min(1000 - sample, max(30, center + 85))
    alt = recipe(who, search, sample)
    if len({tuple(r) for r in (low, high, alt)}) != 3:
        raise ValueError("Expected distinct development settings")
    return {"lower": low, "higher": high, "varied": alt}


def scan():
    players, misses = prior()
    return dict(stage="scan", pairs=24, controls=0, options={k: probes(k, players) for k in misses})


def schedule(choice):
    players, misses = prior()
    stage, pairs, controls = (choice[k] for k in ("stage", "pairs", "controls"))
    if stage not in STAGES or not 0 <= controls <= pairs or not 0 < pairs <= 1000:
        raise ValueError("Unknown stage or invalid pair count")
    options = choice["options"]
    if not options or not set(options) <= set(misses):
        raise ValueError("Unexpected targeted players")
    if stage == "scan" and choice != scan():
        raise ValueError("Development design differs")
    if stage == "check" and (set(options) != set(misses) or (pairs, controls) != (150, 50)):
        raise ValueError("Wrong matched comparison")
    if stage.startswith("repair") and (pairs < 150 or controls):
        raise ValueError("Invalid later check")
    result = []
    for n in range(pairs):
        matches = list(product(sorted(options), design.ANCHORS))
        random.Random(design.seed("v2", stage, n)).shuffle(matches)
        for who, anchor in matches:
            arms = dict(options[who])
            if stage != "scan" and set(arms) != {"proposed"}:
                raise ValueError("Use just one setting for both references")
            if n < controls and players[who]["locked"] != arms["proposed"]:
                arms["previous"] = players[who]["locked"]
            order = sorted(arms)
            index = n % len(order)
            for variant in order[index:] + order[:index]:
                slots = design.pair("v2" + stage, who[:-1], who[-1], anchor, n, {who: arms[variant]})
                for slot in slots:
                    result.append(dict(slot, id=slot["id"] + "-" + variant, variant=variant))
    return result


def freeze(choice, slots):
    lock = runner.freeze(choice["stage"], slots, choice["options"])
    sources = [PLAN, "tools/persona_refine.py", "tools/persona_calibration.py"]
    if choice["stage"] != "scan":
        sources += ["tools/persona_refit.py", "plan/e3_persona_refit_v2.md"]
    lock["code"].update({name: file_hash(name) for name in sources})
    if file_hash(BASELINE) != BASELINE_SHA:
        raise ValueError("Baseline changed")
    return dict(lock, version=2, cutoff=CUTOFF, prior=BASELINE_SHA, choice=json_hash(choice))


def verify(folder, choice, complete_sha):
    slots = schedule(choice)
    lock = freeze(choice, slots)
    complete = read(folder / "complete.json", complete_sha)
    if complete["pin"] != json_hash(lock) or read(folder.parent / (choice["stage"] + ".json")) != choice:
        raise ValueError("Stage or decision changed")
    return slots, analysis.verified_records(folder, slots, lock, complete)


def by_match(slots, rows):
    groups = {}
    if set(rows) != {s["id"] for s in slots}:
        raise ValueError("Missing or extra game")
    for slot in slots:
        row = rows[slot["id"]]
        who, anchor, side, outcome = next(design.sides(slot, row["outcome"]))
        cell = groups.setdefault((who, anchor, slot["variant"]), dict(pairs={}, faults=0, counts=Counter()))
        pair = cell["pairs"].setdefault(slot["pair"], {})
        if side in pair or not row["verified"] and outcome != "U":
            raise ValueError("Duplicate game or unverified winner")
        pair[side] = outcome
        cell["counts"][outcome] += 1
        cell["faults"] += int(not row["verified"])
    for cell in groups.values():
        if any(set(pair) != {"B", "W"} for pair in cell["pairs"].values()):
            raise ValueError("Missing color")
        counts = cell["counts"]
        n = counts.total()
        wins = counts["W"] + counts["D"] / 2
        cell.update(n=n, low=wins / n, high=(wins + counts["U"]) / n)
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--choice-sha")
    args = parser.parse_args()
    os.umask(0o077)
    if (runner.ACTIVE != runner.TEN or sorted(os.sched_getaffinity(0)) != list(runner.TEN.cpus)
            or not os.environ.get("INVOCATION_ID")):
        raise RuntimeError("Use the ten-core match service")
    path = RUN / (args.stage + ".json")
    if args.stage == "scan":
        choice = scan()
        pin = save_json(path, choice)
    else:
        if not args.choice_sha:
            raise ValueError("Missing frozen decision")
        pin = args.choice_sha
        choice = read(path, pin)
    if choice["stage"] != args.stage or pin != json_hash(choice):
        raise ValueError("Wrong decision file")
    slots = schedule(choice)
    if remaining(CUTOFF) < 4.5 * len(slots) + 120:
        raise TimeoutError("Insufficient match time")
    print("decision", pin, len(slots), flush=True)

    def inputs():
        if file_hash(path) != pin:
            raise ValueError("Decision changed")
        return freeze(choice, slots)

    runner.execute(RUN / args.stage, slots, inputs)


if __name__ == "__main__":
    main()
