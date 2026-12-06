"""Compare rank settings on frozen color pairs and matched openings."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from kenggo.match_statistics import _interval, _resample_means


PANELS = ("rank_only", "rank_and_search")
OUTCOMES = ("W", "L", "D", "U")
SCORES = {"W": (1., 1.), "L": (0., 0.), "D": (.5, .5), "U": (0., 1.)}
SEED = 2026120608
REPEATS = 100000


def bootstrap_seed(base, edge, analysis):
    encoded = json.dumps([base, edge, analysis], separators=(",", ":")).encode()
    return int.from_bytes(sha256(encoded).digest()[:8], "big")


def join_results(slots, records, root):
    """Join each original slot once. Only verified original records can supply points."""
    by_id = {}
    for row in records:
        key = row["id"]
        if key in by_id or type(row["verified"]) is not bool or row["outcome"] not in OUTCOMES:
            raise ValueError("Expected one valid record per reconciled slot")
        if not isinstance(row["reason"], str) or not row["reason"]:
            raise ValueError("Reconciled slots must retain their outcome reason")
        by_id[key] = row
    root = root.resolve()
    joined = []
    seen = set()
    for slot in slots:
        key = slot["id"]
        if key in seen:
            raise ValueError("Duplicate frozen slot")
        seen.add(key)
        row = by_id.pop(key, None)
        result = {"outcome": "U", "reason": "missing_record", "verified": False, "sgf": None, "plies": None}
        if row is not None:
            result.update({field: row[field] for field in result})
            if result["plies"] is not None and (type(result["plies"]) is not int or result["plies"] < 0):
                raise ValueError("Move counts must be nonnegative integers")
            if row.get("fault"):
                result["verified"] = False
            path = result["sgf"]
            if path is not None:
                relative = Path(path)
                if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".sgf":
                    raise ValueError("Expected a local relative SGF path")
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("SGF lies outside the study")
                if not path.is_file():
                    result.update(verified=False, reason="missing_sgf", sgf=None)
                elif row.get("sgf_sha256") and sha256(path.read_bytes()).hexdigest() != row["sgf_sha256"]:
                    result.update(verified=False, reason="sgf_hash_mismatch", sgf=None)
            elif result["verified"]:
                result.update(verified=False, reason="missing_sgf")
            if not result["verified"]:
                result["outcome"] = "U"
                result["sgf"] = None
        joined.append({**slot, **result})
    if by_id:
        raise ValueError("Found an unscheduled result")
    return joined


def counts(games):
    totals = Counter(game["outcome"] for game in games)
    return {**{k: totals[k] for k in OUTCOMES}, "N": len(games),
            "verified": sum(game["verified"] for game in games)}


def paired_openings(games):
    openings = defaultdict(dict)
    for game in games:
        color, opening = game["stronger_color"], game["opening"]
        if color not in ("B", "W") or color in openings[opening]:
            raise ValueError("Expected unique color reversals within each opening")
        openings[opening][color] = game
    for colors in openings.values():
        if set(colors) != {"B", "W"} or any(colors["B"][k] != colors["W"][k] for k in ("cohort", "opening_sha256")):
            raise ValueError("Both colors must play the identical opening")
    return openings


def block_score(colors):
    return np.mean([SCORES[colors[color]["outcome"]] for color in ("B", "W")], axis=0)


def intervals(strata, seed, repeats, *, difference=False, adjusted=False):
    """Strata contain paired lower/upper opening scores, or paired score differences."""
    rng = np.random.default_rng(seed)
    pairs = sum(map(len, strata.values()))
    if pairs == 0:
        raise ValueError("Intervals require scheduled openings")
    samples = np.zeros((repeats, 2))
    point = np.zeros(2)
    constant = np.ones(2, dtype=bool)
    for cohort in sorted(strata):
        values = np.asarray(strata[cohort])
        weight = len(values) / pairs
        point += weight * values.mean(axis=0)
        constant &= np.all(values == values[0], axis=0)
        samples += weight * _resample_means(values, rng, repeats)
    width, limits = (2, (-1, 1)) if difference else (1, (0, 1))

    def endpoints(alpha):
        bounds, methods = [], []
        for j, value in enumerate(point):
            dist = np.broadcast_to(samples[:, j:j+1], (repeats, 2))
            ci = _interval([value, value], dist, [constant[j], constant[j]], weight_squares=1 / pairs,
                           width=width, alpha=alpha, limits=limits)
            bounds.append(ci["interval"])
            methods.append(ci["interval_methods"][0])
        return {"alpha": alpha, "interval": [bounds[0][0], bounds[1][1]],
                "if_all_U_worst": bounds[0], "if_all_U_best": bounds[1], "endpoint_methods": methods}

    return {"pairs": pairs, "cohort_pairs": {cohort: len(v) for cohort, v in sorted(strata.items())},
            "score_bounds": point.tolist(), "pointwise": endpoints(.05),
            "adjusted": endpoints(.05/11) if adjusted else None, "bootstrap_seed": seed}


def decision(bounds, tally):
    criteria = []
    if tally["verified"] != tally["N"]:
        criteria.append("incomplete_verified_coverage")
    if 10 * tally["U"] > tally["N"]:
        criteria.append("over_10_percent_unresolved")
    if not criteria:
        if bounds[0] > .5:
            return "supported_step", []
        if bounds[1] < .5:
            return "supported_reversal", []
        criteria.append("adjusted_interval_includes_half")
    return "insufficient_evidence", criteria


def analyze(games, *, base_seed=SEED, repeats=REPEATS):
    by_edge = defaultdict(lambda: defaultdict(list))
    for game in games:
        by_edge[game["edge"]][game["panel"]].append(game)
    edges = sorted(by_edge, key=lambda key: (
        next(iter(by_edge[key].values()))[0]["kind"] != "adjacent", -int(key.split("-")[0][:-1]),
        -int(key.split("-")[1][:-1])))
    cells, contrasts = [], []
    for edge in edges:
        panels = by_edge[edge]
        if set(panels) != set(PANELS):
            raise ValueError("Both panels must be scheduled for every matchup")
        example = panels["rank_only"][0]
        info = {k: example[k] for k in ("edge", "stronger", "weaker", "kind")}
        openings = {}
        for panel in PANELS:
            rows = panels[panel]
            grouped = openings[panel] = paired_openings(rows)
            strata = defaultdict(list)
            for _, colors in sorted(grouped.items()):
                strata[colors["B"]["cohort"]].append(block_score(colors))
            primary = panel == "rank_only" and info["kind"] == "adjacent"
            stats = intervals(strata, bootstrap_seed(base_seed, edge, panel), repeats, adjusted=primary)
            total = counts(rows)
            verdict, exclusions = decision(stats["adjusted"]["interval"], total) if primary else ("descriptive", [])
            colors = {color: counts([g for g in rows if g["stronger_color"] == color]) for color in ("B", "W")}
            reasons = Counter(g["reason"] for g in rows if g["outcome"] == "U")
            first = rows[0]
            cells.append({**info, "panel": panel, **stats, "counts": total, "by_color": colors,
                          "stronger_rule": first["arms"][first["stronger_color"]],
                          "weaker_rule": first["arms"]["W" if first["stronger_color"] == "B" else "B"],
                          "unresolved_reasons": dict(sorted(reasons.items())), "verdict": verdict, "exclusions": exclusions})

        raw, search = (openings[p] for p in PANELS)
        if not search.keys() <= raw.keys():
            raise ValueError("Search requires a matched raw opening at both colors")
        shared = defaultdict(list)
        for opening in sorted(search):
            for color in ("B", "W"):
                if any(search[opening][color][k] != raw[opening][color][k]
                       for k in ("cohort", "opening_sha256", "seeds", "ranks", "opening_actions")):
                    raise ValueError("Cross-panel comparison requires identical openings, colors, ranks and seeds")
            # Subtract opposite endpoints so both assignments of unresolved games survive.
            bounds = block_score(search[opening]) - block_score(raw[opening])[::-1]
            shared[search[opening]["B"]["cohort"]].append(bounds)
        contrast = intervals(shared, bootstrap_seed(base_seed, edge, "shared"), repeats, difference=True)
        matches = {p: counts([g for o in search for g in openings[p][o].values()]) for p in PANELS}
        contrasts.append({**info, **contrast, "by_panel": matches})
    primary = [c for c in cells if c["adjusted"] is not None]
    verdicts = {v: [c["edge"] for c in primary if c["verdict"] == v] for v in (
        "supported_step", "supported_reversal", "insufficient_evidence")}
    return {"cells": cells, "contrasts": contrasts, "primary_edges": verdicts,
            "whole_ladder_supported": len(verdicts["supported_step"]) == 11 and len(primary) == 11,
            "totals": {p: counts([g for g in games if g["panel"] == p]) for p in PANELS},
            "bootstrap": {"base_seed": base_seed, "resamples": repeats, "pointwise_alpha": .05, "adjusted_alpha": .05/11}}
