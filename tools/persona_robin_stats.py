"""Contrast repeatable play, decisions on shared boards and tournament scores."""

from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from tools import persona_calibration as cal
from tools import persona_matches as design
from tools import persona_robin as t
from tools import persona_robin_boards as boards
from tools.persona_data import TRAITS
from tools.persona_names import NAMES

RANKS = design.RANKS
CODES = design.LETTERS
PAIRS = list(combinations(CODES, 2))
LABELS = dict(human="Human SL", original="KengGo")
REVERSE = dict(W="L", L="W", D="D", U="U")


def name(rank, code):
    return LABELS[code] if code in LABELS else NAMES[rank + code]


def results(slot, outcome):
    return {p: outcome if color == slot["stronger_color"] else REVERSE[outcome]
            for color, p in slot["players"].items()}


def opponents(code):
    return [p for p in t.PLAYERS if p != code]


def collect(rounds):
    table = defaultdict(lambda: defaultdict(dict))
    counts = np.zeros((len(t.ROUNDS), len(RANKS), len(t.PLAYERS), len(TRAITS), 2), dtype=np.int64)
    anchors = np.zeros_like(counts)
    for n, _, slots, rows in rounds:
        for s in slots:
            r, row = s["rank"], rows[s["id"]]
            outcome = results(s, row["outcome"])
            for color, other in ("BW", "WB"):
                code, rival = s["players"][color], s["players"][other]
                group = table[r, code, rival][s["pair"]]
                if color in group or row["verified"] != (row["stats"] is not None):
                    raise ValueError("Duplicate color or incorrect measurement mask")
                group[color] = outcome[code]
                if row["verified"]:
                    key = n - 1, RANKS.index(r), t.PLAYERS.index(code)
                    data = row["stats"]["colors"][color]["counts"]
                    counts[key] += data
                    if rival in design.ANCHORS:
                        anchors[key] += data
    return table, counts, anchors


def rates(counts):
    if (counts[..., 1] <= 0).any():
        raise ValueError("Missing behavior rate")
    return counts[..., 0] / counts[..., 1]


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def correlation(x, y):
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x * y).sum() / denominator) if denominator else None


def repeatability(first, second, draws=20000):
    a, b = center(first), center(second)
    if a.shape != b.shape or a.shape[:2] != (12, 10):
        raise ValueError("Expected ten player vectors per level per half")
    products = a @ b.transpose(0, 2, 1) / a.shape[2]
    signal = products.diagonal(axis1=1, axis2=2).mean(1)
    distance = ((a[:, :, None] - b[:, None]) ** 2).sum(3)
    tied = np.isclose(distance, distance.min(2, keepdims=True), atol=1e-15, rtol=1e-12)
    credit = (tied / tied.sum(2, keepdims=True)).diagonal(axis1=1, axis2=2)
    rng = np.random.default_rng(design.seed("robin", "labels"))
    shuffled = np.empty((draws, len(RANKS)))
    for i, matrix in enumerate(products):
        shuffle = rng.permuted(np.broadcast_to(np.arange(10), (draws, 10)), axis=1)
        shuffled[:, i] = matrix[np.arange(10), shuffle].mean(1)

    def stats(observed, null, identified, x, y):
        p = (1 + int((null >= observed - 1e-15).sum())) / (draws + 1)
        return dict(product=float(observed), p=p, identified=float(identified.sum()),
                    correlation=correlation(x, y), n=int(identified.size))

    levels = {r: stats(signal[i], shuffled[:, i], credit[i], a[i], b[i]) for i, r in enumerate(RANKS)}
    return dict(all=stats(signal.mean(), shuffled.mean(1), credit, a, b), levels=levels,
                matched=distance.argmin(2).tolist(), credit=credit.tolist())


def halves(counts):
    return [rates(counts[i::2, :, :10].sum(0)) for i in (0, 1)]


def same_mix(first, second, settings):
    pairs = aligned = later = 0
    for i, rank in enumerate(RANKS):
        for j, k in combinations(range(10), 2):
            if settings[rank + CODES[j]] != settings[rank + CODES[k]]:
                continue
            pairs += 1
            products = (first[i, j] - first[i, k]) * (second[i, j] - second[i, k])
            aligned += int(products.sum() > 0)
            later += int(products[6:].sum() > 0)
    return dict(pairs=pairs, aligned=aligned, later=later)


def style(counts, anchors):
    first, second = halves(counts)
    pooled = rates(counts.sum(0)[:, :10])
    traits = []
    for i, label in enumerate(TRAITS):
        a, b = center(first[..., i]), center(second[..., i])
        candidates = []
        for j, r in enumerate(RANKS):
            for x, y in zip(boards.LEFT, boards.RIGHT):
                gaps = [v[j, x, i] - v[j, y, i] for v in (first, second)]
                if gaps[0] * gaps[1] > 0:
                    high, low = (x, y) if gaps[0] > 0 else (y, x)
                    candidates.append(dict(rank=r, high=CODES[high], low=CODES[low],
                                           gap=float(pooled[j, high, i] - pooled[j, low, i]),
                                           halves=[abs(float(g)) for g in gaps]))
        traits.append(dict(label=label, product=float((a * b).mean()), correlation=correlation(a, b),
                           contrast=max(candidates, key=lambda s: min(s["halves"]), default=None)))
    uninterrupted = counts.copy()
    uninterrupted[5] = 0
    return dict(primary=repeatability(first, second), middle=repeatability(first[..., 6:], second[..., 6:]),
                same_mix=same_mix(first, second, t.release()),
                uninterrupted=repeatability(*halves(uninterrupted)),
                references=repeatability(*halves(anchors)), peers=repeatability(*halves(counts - anchors)),
                traits=traits)


def breakdown(counts, faults):
    n = sum(counts.values())
    low = (counts["W"] + counts["D"] / 2) / n
    high = low + counts["U"] / n
    return dict(n=n, counts=counts, low=low, high=high, faults=faults,
                quality=faults / n > .05 or counts["U"] / n > .20)


def players(rounds, table, counts):
    failures = Counter()
    turns = defaultdict(Counter)
    for _, _, slots, rows in rounds:
        for slot in slots:
            row = rows[slot["id"]]
            for color, other in ("BW", "WB"):
                rank, p, q = slot["rank"], slot["players"][color], slot["players"][other]
                if not row["verified"]:
                    failures[rank, p, q] += 1
                else:
                    turns[rank, p].update(row["stats"]["colors"][color]["turns"])
    settings = t.release()
    out = {}
    for i, r in enumerate(RANKS):
        level = out[r] = {}
        for j, code in enumerate(t.PLAYERS):
            rivals = opponents(code)
            groups = [table[r, code, other] for other in rivals]
            if any(len(g) != len(t.ROUNDS) for g in groups):
                raise ValueError("Incomplete field")
            field, _, _ = cal.score(groups, np.random.default_rng(design.seed("robin", r, code, "score")))
            duels = {}
            for q, g in zip(rivals, groups):
                outcomes = Counter(v for row in g.values() for v in row.values())
                duels[q] = breakdown(outcomes, failures[r, code, q])
            field.update(faults=sum(match["faults"] for match in duels.values()),
                         outside=field["high"] < .4 or field["low"] > .6)
            stats = counts[:, i, j]
            recipe = None if code == "human" else settings.get(r + code, design.STANDARD[r])
            level[code] = dict(name=name(r, code), score=field, duels=duels, turns=turns[r, code],
                               mix=recipe, rates=rates(stats.sum(0)).tolist(), counts=stats.sum(0).tolist(),
                               halves=[stats[k::2].sum(0).tolist() for k in (0, 1)])
    return out


def aggregate(rounds):
    totals, failures = defaultdict(Counter), Counter()
    for _, _, slots, rows in rounds:
        for slot in slots:
            row = rows[slot["id"]]
            outcome = results(slot, row["outcome"])
            black = outcome[slot["players"]["B"]]
            if all(p in outcome for p in design.ANCHORS):
                group, point = "engines", outcome["original"]
            elif any(p in outcome for p in design.ANCHORS):
                group = next(p for p in outcome if p in design.ANCHORS)
                point = REVERSE[outcome[group]]
            else:
                group, point = "peers", black
            for key, result in [(group, point), ("black", black)]:
                totals[key][result] += 1
                failures[key] += int(not row["verified"])
    return {key: breakdown(value, failures[key]) for key, value in totals.items()}


def decision_snapshot(n, slot, game, scores, choices, weights):
    ply = len(game.moves)
    modal = weights.argmax(1)
    return dict(source=slot["id"], folder=boards.recovery.game_root(n, slot["id"]).name,
                ply=ply, color=game.position.to_play, round=n,
                board="".join(game.position.board), choices=choices.tolist(),
                mode=modal.tolist(), mass=weights.max(1).tolist(), distances=scores[:, 2].tolist())


def board_summary(values, ids):
    matrix = np.stack(values)
    by_round = np.asarray(ids)
    if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1 + 1e-12:
        raise ValueError("Invalid board distances")
    groups = [matrix[by_round == n] for n in t.ROUNDS]
    if not all(len(g) for g in groups):
        raise ValueError("No common boards for a round")
    rng = np.random.default_rng(design.seed("robin", "board-bootstrap"))
    totals = np.array([g.mean(1).sum(0) for g in groups])
    sizes = np.array([len(g) for g in groups])
    sample = rng.integers(len(groups), size=(10000, len(groups)))
    draws = totals[sample].sum(1) / sizes[sample].sum(1)[:, None]
    return dict(n=len(values), mean=matrix.mean((0, 1)).tolist(), pairs=matrix.mean(0).tolist(),
                interval=np.quantile(draws, [.025, .975], axis=0).tolist())


def decisions(pin, rounds):
    scores, samples = defaultdict(list), defaultdict(list)
    for n, slot, game, metrics, choices, weights in boards.verify(pin, rounds):
        rank = slot["rank"]
        scores[rank].append(metrics)
        samples[rank].append(decision_snapshot(n, slot, game, metrics, choices, weights))
    levels = {}
    for r in RANKS:
        phases = {}
        for label, prefixes in (("all", boards.PREFIXES), ("opening", boards.PREFIXES[:2]),
                                ("middle", boards.PREFIXES[2:])):
            rows = [(s["round"], scores[r][j]) for j, s in enumerate(samples[r]) if s["ply"] in prefixes]
            phases[label] = board_summary([v for _, v in rows], [n for n, _ in rows])
        levels[r] = dict(**phases, samples=samples[r], sizes=Counter(str(s["ply"]) for s in samples[r]))
    # Keep the twelve rank inputs equally weighted when a prefix is missing.
    overall = {phase: np.mean([levels[r][phase]["mean"] for r in RANKS], axis=0).tolist()
               for phase in ("all", "opening", "middle")}
    return dict(levels=levels, overall=overall, metrics=boards.METRICS, order=PAIRS)


def analyze(rounds, pin):
    table, counts, anchors = collect(rounds)
    all_slots = [dict(id=s["id"], stage="holdout") for _, _, slots, _ in rounds for s in slots]
    all_rows = {k: v for _, _, _, rows in rounds for k, v in rows.items()}
    quality = cal.summary(all_slots, all_rows)["holdout"]
    return dict(style=style(counts, anchors), players=players(rounds, table, counts),
                totals=aggregate(rounds), quality=quality, boards=decisions(pin, rounds),
                rounds=[dict(n=n, counts=d["counts"], seconds=d["seconds"], end=d["utc"])
                        for n, d, _, _ in rounds])
