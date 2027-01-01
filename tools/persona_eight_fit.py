"""Select search probabilities and evaluate exact paired-bootstrap field coverage."""

import argparse
from collections import defaultdict
from itertools import product
import math
import os

import numpy as np

from kenggo.checkpoints import file_hash
from kyu_cross_rank_runtime import read, remaining
from tools import persona_eight as e
from tools import persona_five_fit as fit

PLAN = "plan/e3_persona_eight_fit_v1.md"
SCREEN = "568489e8407f386fbfba89955b970f9c59b065646afa785f45b1fa3cd4f6ba0e"
LEVELS = tuple(tuple(k for k in e.TARGETS if k[:-1] == r) for r in dict.fromkeys(k[:-1] for k in e.TARGETS))


def groups(slots, rows):
    data = {}
    for s in slots:
        row = rows[s["id"]]
        for k, rival, color, outcome in e.d.sides(s, row["outcome"]):
            if k not in e.TARGETS:
                continue
            games = data.setdefault(s["variant"], {}).setdefault(k, {}).setdefault(rival, {})
            pair = games.setdefault(s["repeat"], {})
            if color in pair or not row["verified"] and outcome != "U":
                raise ValueError("Duplicate seat or invalid win")
            pair[color] = (outcome, row["verified"])
    return data


def matched(data, k):
    old, selected = {}, {}
    for rival, games in data["selected"][k].items():
        size = e.CONTROL["anchor" if rival in e.d.ANCHORS else "peer"]
        selected[rival] = {i: games[i] for i in range(size)}
        old[rival] = data.get("old", {}).get(k, {}).get(rival, selected[rival])
        if old[rival].keys() != selected[rival].keys():
            raise ValueError("Control mismatch")
    return old, selected


def quantile(panel, side, q):
    # One unit is a half point. Scale each opponent's total to the same denominator.
    common = math.lcm(*(len(g) for g in panel.values()))
    mass = np.ones(1)
    for rival, games in sorted(panel.items()):
        scores = [sum(int(2 * e.five.calibration.POINTS[g[c][0]][side]) for c in "BW")
                  for g in games.values()]
        n = len(scores)
        single = np.bincount(scores, minlength=5) / n
        repeated = np.ones(1)
        for _ in range(n):
            repeated = np.convolve(repeated, single)
        step = common // n
        total = np.zeros(len(mass) + 4 * common)
        for offset in np.flatnonzero(repeated):
            start = offset * step
            total[start:start + len(mass)] += repeated[offset] * mass
        mass = total
    if not math.isclose(mass.sum(), 1., abs_tol=1e-10):
        raise ValueError("Bootstrap probability missing")
    if np.count_nonzero(mass) == 1:
        return None
    return float(np.searchsorted(mass.cumsum(), q - 1e-13) / (4 * common * len(panel)))


def measure(panel):
    row = fit.score(panel)
    low = quantile(panel, 0, .025)
    high = quantile(panel, 1, .975)
    weight = sum(1 / len(g) for g in panel.values()) / len(panel) ** 2
    radius = math.sqrt(math.log(40) * weight / 2)
    if low is None:
        low = max(0., row["low"] - radius)
    if high is None:
        high = min(1., row["high"] + radius)
    row.update(interval=[low, high], covers=low <= .5 <= high, inside=fit.passes(row))
    return row


def assess(games):
    panels = {q: measure(p) for q, p in fit.panels(games).items()}
    passed = panels["field"]["covers"] and all(s["inside"] for s in panels.values())
    return dict(panels=panels, passed=passed)


def prior():
    latest = e.previous("summary.json")["players"]
    original = read(e.five.SCORES, e.five.TALLY)["players"]
    old = read(e.five.prior.RELEASE / "scores.json", e.five.prior.REPORT)["players"]
    start = {}
    for k in e.TARGETS:
        if k in latest:
            start[k] = (latest[k]["last"]["duels"], {})
            continue
        duels = dict(original[k[:-1]][k[-1]]["duels"])
        for other, player in latest.items():
            if other[:-1] == k[:-1]:
                game = player["last"]["duels"][k[-1]]
                duels[other[-1]] = dict(game, low=1 - game["high"], high=1 - game["low"])
        profile = old[k]
        scores = profile["attempts"][profile["source"]]["panels"]
        start[k] = (duels, {q: scores[q] for q in fit.REFS})
    return start


def models(history, base):
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    def add(k, rival, x, cell, cap=None):
        category = rival if rival in fit.REFS else "peers"
        weight = min(cell["n"], cap) if cap else cell["n"]
        samples[k][category][rival].append((x, (cell["low"] + cell["high"]) / 2,
                                           cell["counts"].get("U", 0) / cell["n"], weight))

    for k, (games, checks) in prior().items():
        for rival, cell in games.items():
            add(k, rival, 0, cell)
        for ref, cell in checks.items():
            add(k, ref, 0, cell, 160)
    for entry in history:
        for label, players in sorted(entry["data"].items()):
            mixes = entry["plan"]["options"][label]
            changes = {k: mix[2] - base[k][2] for k, mix in mixes.items()}
            for k, duels in players.items():
                for rival, pairs in duels.items():
                    add(k, rival, fit.effect(k, rival, changes), fit.score({rival: pairs}))
    result = {}
    for k in e.TARGETS:
        fits = {key: fit.estimate(series) for key, series in samples[k].items()}
        n = sum(v[3] for group in samples[k].values() for series in group.values() for v in series)
        at_zero = [min(1., max(0., a)) for f in fits.values() for a in f["intercept"].values()]
        if len(at_zero) != 11:
            raise ValueError("Missing opponent")
        result[k] = dict(panels=fits, adjustment=(.5 - sum(at_zero) / 11) * 96 / (96 + n))
    return result


def loss(k, model, changes):
    total, penalty = 0., 0.
    for group, line in model["panels"].items():
        for rival, a in line["intercept"].items():
            y = min(1., max(0., a + line["slope"] * fit.effect(k, rival, changes)))
            total += y
            if group in fit.REFS:
                error = abs(y - .5) + line["missing"][rival] / 2
                penalty += max(0., error - .05) ** 2
    return (total / 11 + model["adjustment"] - .5) ** 2 + 1.5 * penalty + .015 * (changes[k] / 1000) ** 2


def select(model, base, active, checked):
    def choices(k):
        if k not in active:
            return [checked[k][-1][2] - base[k][2]]
        if checked[k]:
            grid = range(-150, 151, 5)
        else:
            grid = range(-120, 1, 5) if e.PROBES[k] < 0 else range(0, 121, 5)
        return [v for v in grid if -base[k][2] <= v <= base[k][1]
                and all(abs(base[k][2] + v - mix[2]) >= 15 for mix in checked[k])]

    changes = {}
    for level in LEVELS:
        def objective(vector):
            moves = dict(zip(level, vector))
            values = [loss(k, model[k], moves) for k in level]
            return sum(values), max(values), sum(map(abs, vector)), vector
        changes.update(zip(level, min(product(*(choices(k) for k in level)), key=objective)))
    return changes


def propose(history):
    games, checked = fit.latest(history)
    active = [k for k in e.TARGETS if k not in games or not assess(games[k])["passed"]]
    if not active or len(history) >= len(e.STAGES):
        return None
    base = e.baseline()
    model = models(history, base)
    moves = select(model, base, active, checked)
    mixes = {k: e.d.shift(base[k], v) for k, v in moves.items()}
    plan = e.choice(e.STAGES[len(history)], mixes, base, active)
    return dict(plan, models=model, changes=moves, previous=history[-1]["digest"],
                fitter=file_hash(__file__), shared=file_hash(fit.__file__), rule=file_hash(PLAN))


def chain(stage, digest):
    records = []
    for label in reversed(e.STAGES[:e.STAGES.index(stage) + 1]):
        entry = e.verify(label, digest)
        if label == "screen" and file_hash(e.RUN / label / "plan.json") != SCREEN:
            raise ValueError("Wrong screen")
        digest = entry["plan"].get("previous")
        records.append(dict(entry, data=groups(entry["slots"], entry["rows"])))
    history = []
    for record in reversed(records):
        if history and propose(history) != record["plan"]:
            raise ValueError("Selection does not reproduce")
        history.append(record)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=e.STAGES)
    parser.add_argument("digest")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    history = chain(args.stage, args.digest)
    for k, games in fit.latest(history)[0].items():
        row = assess(games)
        print(k, row["passed"], {a: [round(x * 100, 3) for x in (g["low"], g["high"], *g["interval"])]
                                 for a, g in row["panels"].items()})
    plan = propose(history)
    if plan:
        size = len(e.schedule(plan, e.baseline()))
        rate = max(6., *(x["seconds"] / len(x["slots"]) for x in history))
        print(plan["stage"], size, plan["active"], plan["changes"], rate, remaining(e.CUTOFF))
        if args.prepare:
            if remaining(e.CUTOFF) < 600 + rate * size:
                raise TimeoutError("Insufficient time for next check")
            print(e.prepare(plan))


if __name__ == "__main__":
    main()
