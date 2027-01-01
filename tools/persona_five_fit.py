"""Fit search rates from completed stages and lock the next comparison."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import os

from kenggo.checkpoints import file_hash
from kyu_cross_rank_runtime import read, remaining
from tools import persona_five as t

SCREEN = "ace1f264852291b610233bb8c70858304313d3a6c77d6db4a763c69031b3883a"
PLAN = "plan/e3_persona_five_fit_v1.md"
ROSTER = t.TARGETS
REFS = t.d.ANCHORS
LEVELS = (("12kJ",), ("8kA", "8kI"), ("7kJ",), ("6kC",))


def groups(slots, rows):
    data = {}
    for s in slots:
        row = rows[s["id"]]
        for k, rival, color, outcome in t.d.sides(s, row["outcome"]):
            if k not in ROSTER:
                continue
            by_player = data.setdefault(s["variant"], {}).setdefault(k, {})
            pair = by_player.setdefault(rival, {}).setdefault(s["repeat"], {})
            if color in pair or not row["verified"] and outcome != "U":
                raise ValueError("Duplicate or invalid result")
            pair[color] = (outcome, row["verified"])
    return data


def matched(data, k):
    old, new = {}, {}
    for rival, games in data["selected"][k].items():
        n = 60 if rival in REFS else 12
        new[rival] = {i: games[i] for i in range(n)}
        old[rival] = data.get("old", {}).get(k, {}).get(rival, new[rival])
        if old[rival].keys() != new[rival].keys():
            raise ValueError("Unmatched comparison")
    return old, new


def score(panel):
    colors = {c: Counter() for c in "BW"}
    low = high = faults = 0
    for games in panel.values():
        points = missing = 0
        for pair in games.values():
            if set(pair) != set("BW"):
                raise ValueError("Incomplete color pair")
            for c, (outcome, verified) in pair.items():
                colors[c][outcome] += 1
                faults += int(not verified)
                points += t.calibration.POINTS[outcome][0]
                missing += int(outcome == "U")
        low += points / (2 * len(games))
        high += (points + missing) / (2 * len(games))
    counts = colors["B"] + colors["W"]
    return dict(n=counts.total(), low=low / len(panel), high=high / len(panel),
                counts=counts, colors=colors, faults=faults)


def passes(cell):
    return (cell["low"] >= .4 - 1e-12 and cell["high"] <= .6 + 1e-12
            and cell["faults"] <= .05 * cell["n"] and cell["counts"]["U"] <= .2 * cell["n"])


def panels(games):
    if len(games) != 11 or not set(REFS) <= games.keys():
        raise ValueError("Expected all eleven rivals")
    return dict(field=games, **{a: {a: games[a]} for a in REFS})


def grade(games):
    return all(passes(score(panel)) for panel in panels(games).values())


def effect(who, opponent, changes):
    return (changes[who] - changes.get(who[:-1] + opponent, 0)) / 1000


def estimate(series):
    means, missing = {}, {}
    xy, xx = 2 * 1.1, 2.
    for rival, values in sorted(series.items()):
        n = sum(w for *_, w in values)
        a, b, missing[rival] = [sum(row[i] * row[3] for row in values) / n for i in range(3)]
        means[rival] = a, b
        for x, y, _, w in values:
            xx += w * (x - a) ** 2
            xy += w * (x - a) * (y - b)
    slope = max(.25, min(2.5, xy / xx))
    return dict(slope=slope, missing=missing, intercept={r: y - x * slope for r, (x, y) in means.items()})


def models(history, base):
    earlier = read(t.prior.RELEASE / "scores.json", t.prior.REPORT)["players"]
    prior = read(t.SCORES, t.TALLY)["players"]
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def add(k, rival, x, cell, cap=None):
        group = rival if rival in REFS else "peers"
        weight = min(cell["n"], cap) if cap else cell["n"]
        samples[k][group][rival].append((x, (cell["low"] + cell["high"]) / 2,
                                         cell["counts"].get("U", 0) / cell["n"], weight))

    for k in ROSTER:
        p = earlier[k]
        for ref in REFS:
            add(k, ref, 0, p["attempts"][p["source"]]["panels"][ref], cap=96)
        for rival, cell in prior[k[:-1]][k[-1]]["duels"].items():
            add(k, rival, 0, cell)
    for entry in history:
        for label, players in sorted(entry["data"].items()):
            mixes = entry["plan"]["options"][label]
            changes = {k: mix[2] - base[k][2] for k, mix in mixes.items()}
            for k, games in players.items():
                for rival, pairs in games.items():
                    add(k, rival, effect(k, rival, changes), score({rival: pairs}))
    return {k: {group: estimate(values) for group, values in s.items()} for k, s in samples.items()}


def loss(k, fits, changes):
    scores, missing = {}, {}
    for group, model in fits[k].items():
        for rival, intercept in model["intercept"].items():
            y = intercept + model["slope"] * effect(k, rival, changes)
            scores[rival] = max(0., min(1., y))
            missing[rival] = model["missing"][rival]
    if len(scores) != 11:
        raise ValueError("Missing opponent model")
    field = abs(sum(scores.values()) / 11 - .5) + sum(missing.values()) / 22
    errors = [abs(scores[ref] - .5) + missing[ref] / 2 for ref in REFS]
    return max(field, *errors) + .25 * field + .02 * abs(changes[k]) / 1000


def latest(history):
    lineups, checked = {}, defaultdict(list)
    for record in history[1:]:
        for k in record["plan"]["active"]:
            checked[k].append(record["plan"]["options"]["selected"][k])
        for k, cells in record["data"]["selected"].items():
            lineups.setdefault(k, {}).update(cells)
    return lineups, checked


def propose(history):
    base = t.baseline()
    lineups, checked = latest(history)
    active = [k for k in ROSTER if k not in lineups or not grade(lineups[k])]
    if not active or len(history) >= len(t.STAGES):
        return None
    fits = models(history, base)

    def allowed(k):
        if k not in active:
            return [checked[k][-1][2] - base[k][2]]
        if not checked[k]:
            return range(-100, 1, 5) if k == "8kA" else range(0, 101, 5)
        return [v for v in range(-120, 121, 5) if -base[k][2] <= v <= base[k][1]
                and all(abs(base[k][2] + v - mix[2]) >= 20 for mix in checked[k])]

    moves = {}
    for level in LEVELS:
        def objective(vector):
            changes = dict(zip(level, vector))
            costs = [loss(k, fits, changes) for k in level]
            return sum(costs), max(costs), sum(map(abs, vector)), vector

        selected = min(product(*(allowed(k) for k in level)), key=objective)
        moves.update(zip(level, selected))
    mixes = {k: t.d.shift(base[k], v) for k, v in moves.items()}
    plan = t.choice(t.STAGES[len(history)], mixes, base, active)
    return dict(plan, models=fits, changes=moves, previous=history[-1]["digest"],
                fitter=file_hash(__file__), rule=file_hash(PLAN))


def chain(stage, digest):
    records = []
    for label in reversed(t.STAGES[:t.STAGES.index(stage) + 1]):
        root = t.RUN / label
        done = read(root / "complete.json", digest)
        pin = done["plan"]
        if label == "screen" and pin != SCREEN:
            raise ValueError("Wrong screen")
        plan, slots, rows = t.verify(label, pin, digest)
        records.append(dict(plan=plan, slots=slots, rows=rows, data=groups(slots, rows), digest=digest,
                            seconds=done["seconds"]))
        digest = plan.get("previous")
    history = []
    for entry in reversed(records):
        if history and entry["plan"] != propose(history):
            raise ValueError("Selection does not reproduce")
        history.append(entry)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=t.STAGES)
    parser.add_argument("digest")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    history = chain(args.stage, args.digest)
    current, _ = latest(history)
    for k, games in current.items():
        print(k, grade(games), [(a, round(score(g)["low"], 4), round(score(g)["high"], 4))
                                for a, g in panels(games).items()])
    plan = propose(history)
    if plan:
        size = len(t.schedule(plan, t.baseline()))
        cost = max(6., *(x["seconds"] / len(x["slots"]) for x in history))
        print(plan["stage"], size, plan["active"], plan["changes"], cost, remaining(t.CUTOFF))
        if args.prepare:
            if remaining(t.CUTOFF) < 600 + cost * size:
                raise TimeoutError("Insufficient remaining match time")
            print(t.prepare(plan))


if __name__ == "__main__":
    main()
