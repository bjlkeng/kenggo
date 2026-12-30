"""Lock new search and sample rates from previous color-balanced series only."""

import argparse
from datetime import datetime, timezone
from itertools import product
from math import floor
import os

import numpy as np

from kenggo.checkpoints import file_hash, save_json
from kyu_cross_rank_runtime import read
from tools import persona_refine as r

ANCHORS = r.design.ANCHORS
SCAN = "269559699dba680571890d9fd914a706d654b37abc0987fc831fa64473329d63"


def initial():
    players, misses = r.prior()
    data = {(key, opp): list(r.history(row, opp)) for key, row in players.items() for opp in ANCHORS}
    checked = {k: [players[k]["locked"]] for k in misses}
    return data, checked, misses


def append(data, checked, choice, cells):
    stage = choice["stage"]
    players, _ = r.prior()
    failures = []
    for who, options in choice["options"].items():
        for opponent in ANCHORS:
            for arm, recipe in options.items():
                data[who, opponent].append((recipe, cells[who, opponent, arm]))
            if (who, opponent, "previous") in cells:
                data[who, opponent].append((players[who]["locked"], cells[who, opponent, "previous"]))
        if stage != "scan":
            checked[who].append(options["proposed"])
            if not all(r.passed(cells[who, opp, "proposed"]) for opp in ANCHORS):
                failures.append(who)
    return sorted(failures) if stage != "scan" else sorted(choice["options"])


def centered(series):
    xy = np.array([[sum(w[2:]) / 1000, -w[0] / 1000, r.midpoint(cell)] for w, cell in series])
    n = np.array([cell["n"] for _, cell in series])
    avg = np.average(xy, axis=0, weights=n)
    scatter = ((xy - avg) * n[:, None]).T @ (xy - avg)
    missing = sum(c["counts"].get("U", 0) for _, c in series) / int(n.sum())
    return avg, scatter, missing


def slopes(scatter, prior, penalty):
    """Solve the two-variable bounded ridge problem on the interior and all four edges."""
    a = scatter[:2, :2] + penalty * np.eye(2)
    b = scatter[:2, 2] + penalty * np.array(prior)
    bounds = (2.5, 2.)
    points = [np.clip(np.linalg.solve(a, b), 0., bounds)]
    for fixed in (0, 1):
        free = 1 - fixed
        for t in (0., bounds[fixed]):
            x = np.zeros(2)
            x[fixed] = t
            x[free] = np.clip((b[free] - a[free, fixed] * t) / a[free, free], 0., bounds[free])
            points.append(x)
    return min(points, key=lambda x: x @ a @ x - 2 * x @ b)


def fit(stats, who, opp):
    shared = np.zeros((3, 3))
    for (other, ref), (_, matrix, _) in stats.items():
        if ref == opp and other != who:
            distance = abs(int(other[:-2]) - int(who[:-2]))
            shared += max(0., 1 - distance / 3) * matrix
    pooled = slopes(shared, [1.1, .6], 2)
    center, matrix, missing = stats[who, opp]
    coefs = slopes(matrix, pooled, 1)
    b = center[2] - center[:2] @ coefs
    return dict(shared=pooled.tolist(), search=float(coefs[0]), sample=-float(coefs[1]),
                intercept=float(b), unresolved=missing)


def select(who, series, models, checked, repair):
    previous = r.coordinates(checked[0])
    tried = {r.coordinates(w) for w, _ in series}
    search, sample = zip(*tried)
    low = max(0, min(search) - 60)
    high = min(1000, max(search) + 60)
    ceiling = min(550, max(sample) + 80)
    grid = product(range((low + 4) // 5 * 5, high + 1, 5), range(0, ceiling + 1, 5))
    choices = {point for point in grid if sum(point) <= 1000} | tried
    if repair:
        for old in checked:
            choices = {p for p in choices if sum(abs(a - b) for a, b in zip(old, r.recipe(who, *p))) >= 40}
    if not choices:
        raise ValueError("No distinct rate for this player")

    def objective(point):
        search, raw = point
        error = max(abs(m["intercept"] + (search * m["search"] + raw * m["sample"]) / 1000 - .5)
                    + .5 * m["unresolved"] for m in models.values())
        change = abs(search - previous[0]) + abs(raw - previous[1])
        return (round(error + .02 * change / 1000, 12), change, raw, search)

    best = min(choices, key=objective)
    return r.recipe(who, *best)


def pair_count(stage, size, seconds, cost):
    if stage == "check":
        return 150
    if stage not in ("repair1", "repair2") or not size or seconds <= 0:
        raise ValueError("Invalid repair request")
    available = floor(.90 * seconds / (max(6.5, cost) * 4 * size))
    if available < 150:
        raise TimeoutError("Insufficient time for another complete round")
    if stage == "repair1":
        return min(300, max(150, floor(.65 * available)))
    return min(500, available)


def choice_for(stage, context, history, when):
    data, checked, pending = context
    if not pending:
        raise ValueError("No misses remain")
    cost = max(row["seconds"] / row["games"] for row in history.values())
    remaining = (datetime.fromisoformat(r.CUTOFF) - datetime.fromisoformat(when)).total_seconds()
    pairs = pair_count(stage, len(pending), remaining, cost)
    stats = {key: centered(series) for key, series in data.items()}
    coefficients = {who: {opp: fit(stats, who, opp) for opp in ANCHORS} for who in pending}
    options = {}
    for who in pending:
        w = select(who, data[who, "human"], coefficients[who], checked[who], stage != "check")
        options[who] = {"proposed": w}
    return dict(stage=stage, selected_at=when, history=history, models=coefficients,
                pairs=pairs, controls=50 if stage == "check" else 0, options=options)


def replay(last, pin):
    """Walk forward, regenerating every decision before using any outcomes from it."""
    data, checked, pending = initial()
    history, stages = {}, {}
    for stage in r.STAGES[:r.STAGES.index(last) + 1]:
        folder = r.RUN / stage
        choice = read(r.RUN / (stage + ".json"))
        expected = r.scan() if stage == "scan" else choice_for(
            stage, (data, checked, pending), history.copy(), choice["selected_at"])
        if choice != expected:
            raise ValueError(f"{stage} selection did not reproduce")
        digest = file_hash(folder / "complete.json")
        done = read(folder / "complete.json", digest)
        if (stage == last and digest != pin) or (stage == "scan" and done["pin"] != SCAN):
            raise ValueError("Wrong experiment receipts")
        if stage == "check" and "continuation" in done:
            from tools.persona_recover import verify
            slots, rows = verify(choice, done)
        else:
            slots, rows = r.verify(folder, choice, digest)
        if stage != "scan":
            selected = datetime.fromisoformat(choice["selected_at"])
            latest = datetime.fromisoformat(list(history.values())[-1]["utc"])
            startup = read(folder / "preflight.json", done["preflight"])
            if not latest <= selected <= datetime.fromisoformat(startup["utc"]):
                raise ValueError("Selection outside the gap between stages")
        cells = r.by_match(slots, rows)
        pending = append(data, checked, choice, cells)
        history[stage] = dict(sha256=digest, seconds=done["seconds"], utc=done["utc"], games=len(slots))
        stages[stage] = (choice, cells, slots, rows)
    return (data, checked, pending), history, stages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=r.STAGES[1:])
    parser.add_argument("previous_sha")
    args = parser.parse_args()
    os.umask(0o077)
    previous = r.STAGES[r.STAGES.index(args.stage) - 1]
    context, history, _ = replay(previous, args.previous_sha)
    print("remaining", len(context[2]), sorted(context[2]), flush=True)
    if context[2]:
        choice = choice_for(args.stage, context, history, datetime.now(timezone.utc).isoformat())
        slots = r.schedule(choice)
        pin = save_json(r.RUN / (args.stage + ".json"), choice)
        print(args.stage, pin, len(slots), choice["pairs"], flush=True)


if __name__ == "__main__":
    main()
