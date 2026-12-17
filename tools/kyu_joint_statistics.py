"""Select and confirm one move rule using both calibration panels and whole color pairs."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from kenggo.match_statistics import _interval, _resample_means
from kyu_cross_rank_statistics import SCORES, bootstrap_seed, counts


RANKS = tuple(f"{rank}k" for rank in range(12, 0, -1))
EDGES = tuple(f"{weaker}-{stronger}" for weaker, stronger in zip(RANKS, RANKS[1:]))
CELLS = tuple(("sl", rank) for rank in RANKS) + tuple(("self", edge) for edge in EDGES)
PANELS = ("sl", "self")
METRICS = (*PANELS, "minimax")
CONTROLS = ("raw", "legacy")
COLORS = ("B", "W")
SEED = 2026120609
REPEATS = 20000
MIN_GAIN = .03
NONINFERIOR_MARGIN = .05
ADJUSTED_ALPHA = .05 / 6
EMPTY_OPENING_SHA256 = sha256(b"[]").hexdigest()
_RECONSTRUCT = object()


def target_score(panel, edge):
    if panel == "sl" and edge in RANKS:
        return .5
    if panel != "self" or edge not in EDGES:
        raise ValueError("Expected a same-rank Human SL or adjacent self-play matchup")
    weaker, stronger = (int(rank[:-1]) for rank in edge.split("-"))
    weak_rating, strong_rating = 2100 - 100 * weaker, 2100 - 100 * stronger
    return 1 / (1 + ((3300 - strong_rating) / (3300 - weak_rating)) ** 7)


TARGETS = np.array([target_score(*cell) for cell in CELLS])


def _result(receipt):
    if receipt is None:
        return {"outcome": "U", "verified": False, "reason": "missing_receipt"}
    outcome, verified, reason = (receipt[k] for k in ("outcome", "verified", "reason"))
    if outcome not in SCORES or type(verified) is not bool or not isinstance(reason, str) or not reason:
        raise ValueError("Invalid reduced game receipt")
    return {"outcome": outcome if verified else "U", "verified": verified, "reason": reason}


def _validate_slots(slots, receipts):
    ids = {s["id"] for s in slots}
    if len(ids) != len(slots) or not set(receipts) <= ids:
        raise ValueError("Repeated scheduled ID or receipt for an unscheduled game")


def _match_field(seen, key, value, field):
    if seen.setdefault(key, value) != value:
        raise ValueError(f"Inconsistent {field} for matched slots")


@dataclass
class Stage:
    methods: tuple
    blocks: dict
    trials: dict
    values: np.ndarray
    cells: list
    summaries: dict


def paired_cells(slots, receipts, methods, matchups):
    games, blocks, matches, trials, starts = {}, {}, {}, {}, {}
    for slot in slots:
        panel, edge, color, method = (slot[k] for k in ("panel", "edge", "stronger_color", "method"))
        if (panel, edge) not in matchups or color not in COLORS or method not in methods:
            raise ValueError("Unexpected panel, matchup, color or method")
        opening, cohort = slot["opening"], slot["cohort"]
        block_pin, start_pin = slot["block_sha256"], slot["opening_sha256"]
        if type(opening) is not int or not all(isinstance(v, str) and v for v in (cohort, block_pin, start_pin)):
            raise ValueError("Invalid opening identity or cohort")
        actions = tuple(slot["opening_actions"])
        if ((panel == "self" and (block_pin != start_pin or len(actions) != 8))
                or (panel == "sl" and (start_pin != EMPTY_OPENING_SHA256 or actions))):
            raise ValueError("Unexpected starting position for the panel")
        _match_field(blocks, opening, (cohort, block_pin), "block identity or cohort")
        # Human SL starts empty. The paired seed block carries the self-play opening's cohort.
        start_key = (panel, None if panel == "sl" else opening)
        _match_field(starts, start_key, (start_pin, actions), "starting position")
        ranks, seeds = slot["ranks"], slot["seeds"]
        if set(ranks) != set(COLORS) or set(seeds) != set(COLORS) or any(type(s) is not int for s in seeds.values()):
            raise ValueError("Both players require ranks and integer seeds")
        weaker, stronger = (edge, edge) if panel == "sl" else edge.split("-")
        other = "W" if color == "B" else "B"
        if ranks[color] != stronger or ranks[other] != weaker:
            raise ValueError("Rank assignments disagree with the scoring perspective")
        key = (panel, edge, opening, color)
        seed_pair = (seeds["B"], seeds["W"])
        _match_field(matches, key, seed_pair, "player seeds")
        _match_field(trials, (panel, edge, color, seed_pair), opening, "random trial reused across blocks")
        game_key = (method, *key)
        if game_key in games:
            raise ValueError("Repeated game for one color of a pair")
        games[game_key] = _result(receipts.get(slot["id"]))

    order = sorted(blocks)
    if len({block_pin for _, block_pin in blocks.values()}) != len(blocks):
        raise ValueError("An opening block was scheduled under more than one ID")
    if not blocks or len(games) != len(methods) * len(matchups) * len(blocks) * 2:
        raise ValueError(f"Each scheduled method needs all {len(matchups)} cells on the same blocks in both colors")
    values = np.empty((len(order), len(methods), len(matchups), 2))
    details = []
    for mi, method in enumerate(methods):
        for ci, (panel, edge) in enumerate(matchups):
            colors = {color: [games[method, panel, edge, opening, color] for opening in order] for color in COLORS}
            pair_scores = [np.array([SCORES[r["outcome"]] for r in rows]) for rows in colors.values()]
            values[:, mi, ci, :] = (pair_scores[0] + pair_scores[1]) / 2
            rows = colors["B"] + colors["W"]
            scored = counts(rows)
            lo = (scored["W"] + .5 * scored["D"]) / scored["N"]
            hi = lo + scored["U"] / scored["N"]
            target = target_score(panel, edge)
            details.append({"method": method, "panel": panel, "edge": edge, "target": float(target),
                            "pairs": len(order), "counts": scored, "by_color": {k: counts(v) for k, v in colors.items()},
                            "unresolved_reasons": dict(sorted(Counter(r["reason"] for r in rows if r["outcome"] == "U").items())),
                            "score_bounds": [lo, hi],
                            "distance_bounds": [max(0., lo-target, target-hi), max(abs(lo-target), abs(hi-target))]})

    return {o: blocks[o] for o in order}, trials, values, details


def _prepare(slots, receipts, methods):
    blocks, trials, values, details = paired_cells(slots, receipts, methods, CELLS)
    metrics = _distances(values.mean(axis=0))
    summaries = {}
    for mi, method in enumerate(methods):
        panels, issues = {}, []
        for pi, panel in enumerate(PANELS):
            cells = [c for c in details if c["method"] == method and c["panel"] == panel]
            totals = dict(sum((Counter(c["counts"]) for c in cells), Counter()))
            totals = {k: totals.get(k, 0) for k in (*SCORES, "N", "verified")}
            if min(c["pairs"] for c in cells) < 2:
                issues.append(f"{panel}: fewer than two opening pairs per cell")
            if 20 * (totals["N"] - totals["verified"]) > totals["N"]:
                issues.append(f"{panel}: more than 5% unverified")
            if 5 * totals["U"] > totals["N"]:
                issues.append(f"{panel}: more than 20% unresolved")
            if any(2 * c["counts"]["U"] >= c["counts"]["N"] for c in cells):
                issues.append(f"{panel}: at most half resolved in a cell")
            panels[panel] = {"counts": totals, "distance_bounds": metrics[mi, pi].tolist(),
                             "worst_distance": float(metrics[mi, pi, 1])}
        summaries[method] = {"eligible": not issues, "quality_failures": issues, "panels": panels,
                             "minimax_distance_bounds": metrics[mi, 2].tolist(),
                             "minimax_loss": float(metrics[mi, 2, 1]),
                             "average_loss": float(metrics[mi, :2, 1].mean())}
    return Stage(methods, blocks, trials, values, details, summaries)


def _distances(scores):
    """Aggregate the distance of each cell's possible score to its own target."""
    lo, hi = scores[..., 0], scores[..., 1]
    nearest = np.maximum(0., np.maximum(lo - TARGETS, TARGETS - hi))
    farthest = np.maximum(abs(lo - TARGETS), abs(hi - TARGETS))
    cells = np.stack([nearest, farthest], axis=-1)
    sl = cells[..., :len(RANKS), :].mean(axis=-2)
    selfplay = cells[..., len(RANKS):, :].mean(axis=-2)
    return np.stack([sl, selfplay, np.maximum(sl, selfplay)], axis=-2)


def _selection(stage, candidates):
    eligible = [m for m in candidates if stage and stage.summaries[m]["eligible"]]
    # Round only the sort keys to avoid machine-precision differences breaking a tie.
    def key(method):
        return tuple(round(stage.summaries[method][k], 12) for k in ("minimax_loss", "average_loss"))
    selected = min(eligible, key=key) if eligible else None
    reason = "minimum_joint_loss" if selected is not None else "no_eligible_candidate"
    if stage is None:
        reason = "screen_not_scheduled"
    return {"selected": selected, "reason": reason, "method_order": list(candidates),
            "methods": stage.summaries if stage is not None else {}}


def _candidates(method_order):
    order = tuple(method_order)
    if (not order or any(not isinstance(m, str) or not m for m in order)
            or len(set(order)) != len(order) or set(order) & set(CONTROLS)):
        raise ValueError("A fixed distinct candidate order must exclude the two controls")
    return order


def select_method(slots, receipts, method_order):
    """Lock one complete ladder using screening evidence only. Null leaves both controls."""
    slots, candidates = list(slots), _candidates(method_order)
    _validate_slots(slots, receipts)
    if any(s["stage"] != "screen" for s in slots):
        raise ValueError("Only screening slots may select the method")
    stage = _prepare(slots, receipts, (*CONTROLS, *candidates)) if slots else None
    return _selection(stage, candidates)


def _samples(stage, stage_name, repeats):
    cohorts = defaultdict(list)
    for i, (cohort, _) in enumerate(stage.blocks.values()):
        cohorts[cohort].append(i)
    seed = bootstrap_seed(SEED, stage_name, "shared_block")
    rng = np.random.default_rng(seed)
    sampled = np.zeros((repeats, *stage.values.shape[1:]))
    constant = np.ones(stage.values.shape[1:], dtype=bool)
    for cohort in sorted(cohorts):
        block = stage.values[cohorts[cohort]]
        constant &= np.all(block == block[0], axis=0)
        sampled += (len(block) / len(stage.blocks)) * _resample_means(block, rng, repeats)
    mean = stage.values.mean(axis=0)
    for i, row in enumerate(stage.cells):
        mi, ci = divmod(i, len(CELLS))
        interval = _interval(mean[mi, ci], sampled[:, mi, ci], constant[mi, ci],
                             weight_squares=1 / len(stage.blocks), width=1, alpha=.05, limits=(0, 1))
        row["score_interval_95"] = interval["interval"]
        row["interval_methods"] = interval["interval_methods"]
    losses = _distances(sampled)
    loss_intervals = {}
    for mi, method in enumerate(stage.methods):
        loss_intervals[method] = {}
        for i, name in enumerate(METRICS):
            # Unresolved outcomes can put the loss anywhere between its two endpoints.
            loss_intervals[method][name] = _loss_interval(losses[:, mi, i], logical_lower=0, simultaneous=False)
    output = {"cells": stage.cells, "methods": stage.summaries, "pairs_per_cell": len(stage.blocks),
              "cohort_pairs": {k: len(v) for k, v in sorted(cohorts.items())}, "bootstrap_seed": seed,
              "loss_intervals": loss_intervals}
    return output, losses


def _difference_bounds(method, control):
    return np.stack((method[..., 0] - control[..., 1], method[..., 1] - control[..., 0]), axis=-1)


def _loss_interval(draws, *, logical_lower, simultaneous):
    # Loss is nonlinear in the cell scores. If an endpoint has no observed spread,
    # retain its full logical bound rather than claiming zero sampling uncertainty.
    lows, highs = draws[:, 0], draws[:, 1]
    const_low, const_high = np.ptp(lows) < 1e-12, np.ptp(highs) < 1e-12
    lower = logical_lower if const_low else float(np.quantile(lows, .025))
    upper = 1. if const_high else float(np.quantile(highs, .975))
    result = {"pointwise_95": [lower, upper], "endpoint_methods": [
        "logical_bound" if flag else "paired_block_bootstrap" for flag in (const_low, const_high)]}
    if simultaneous:
        result["simultaneous_lower"] = logical_lower if const_low else float(np.quantile(lows, ADJUSTED_ALPHA))
        result["simultaneous_upper"] = 1. if const_high else float(np.quantile(highs, 1 - ADJUSTED_ALPHA))
    return result


def _comparison(stage, sampled, method, control, *, simultaneous):
    mi, ci = stage.methods.index(method), stage.methods.index(control)
    points = _distances(stage.values.mean(axis=0))
    bounds = _difference_bounds(points[mi], points[ci])
    draws = _difference_bounds(sampled[:, mi], sampled[:, ci])
    metrics = {}
    for k, name in enumerate(METRICS):
        metrics[name] = {"pessimistic_loss_change": float(points[mi, k, 1] - points[ci, k, 1]),
                         "difference_bounds": bounds[k].tolist(),
                         **_loss_interval(draws[:, k], logical_lower=-1., simultaneous=simultaneous)}
    return {"method": method, "control": control, "metrics": metrics}


def _confirmation(stage, distributions, selected):
    control_comparison = _comparison(stage, distributions, "legacy", "raw", simultaneous=False)
    if selected is None:
        return {"verdict": "controls_only", "selected": None, "strict_dominance": False,
                "comparisons": [control_comparison]}

    comparisons = [_comparison(stage, distributions, selected, control, simultaneous=True) for control in CONTROLS]
    primary = [row["metrics"] for row in comparisons]
    material = all(round(m["minimax"]["pessimistic_loss_change"], 12) <= -MIN_GAIN for m in primary)
    point_tradeoff = material and all(round(m[p]["pessimistic_loss_change"], 12) <= NONINFERIOR_MARGIN
                                      for m in primary for p in PANELS)
    minimax_better = all(m["minimax"]["simultaneous_upper"] < 0 for m in primary)
    no_material_regression = all(round(m[p]["simultaneous_upper"], 12) <= NONINFERIOR_MARGIN for m in primary for p in PANELS)
    quality = all(row["eligible"] for row in stage.summaries.values())
    sufficient = len(stage.blocks) >= 8 and len({cohort for cohort, _ in stage.blocks.values()}) >= 2
    supported = quality and sufficient and material and minimax_better and no_material_regression
    dominance = quality and sufficient and all(m[p]["simultaneous_upper"] < 0 for m in primary for p in PANELS)
    adverse = []
    for comparison in comparisons:
        for metric, value in comparison["metrics"].items():
            worsening = value["pessimistic_loss_change"]
            lower = value["simultaneous_lower"]
            if metric == "minimax":
                harm = round(worsening, 12) >= MIN_GAIN and lower > 0
            else:
                harm = round(lower, 12) > NONINFERIOR_MARGIN
            if harm:
                adverse.append({"control": comparison["control"], "metric": metric,
                                "observed_change": worsening, "simultaneous_lower": lower})
    if not quality or not sufficient:
        verdict = "descriptive_only"
    elif supported:
        verdict = "supported_tradeoff"
    else:
        verdict = "adverse" if adverse else "inconclusive"
    return {"verdict": verdict, "selected": selected, "strict_dominance": dominance,
            "adverse_comparisons": adverse,
            "passes_quality": quality, "sufficient_pairs_and_cohorts": sufficient, "fewer_than_20_pairs": len(stage.blocks) < 20,
            "minimax_gain_at_least_3pp_against_both_controls": material, "point_tradeoff": point_tradeoff,
            "both_minimax_upper_bounds_below_zero": minimax_better, "family_upper_bounds_at_most_5pp": no_material_regression,
            "comparisons": [*comparisons, control_comparison]}


def analyze(slots, receipts, method_order, *, repeats=REPEATS, selected=_RECONSTRUCT):
    """Reconstruct the selection and estimate outcomes on the separately admitted confirmation schedule."""
    slots, candidates = list(slots), _candidates(method_order)
    _validate_slots(slots, receipts)
    if type(repeats) is not int or repeats < 2:
        raise ValueError("At least two bootstrap resamples are required")
    grouped = {"screen": [], "confirm": []}
    for slot in slots:
        if slot["stage"] not in grouped:
            raise ValueError("Unexpected joint calibration stage")
        grouped[slot["stage"]].append(slot)
    screen = _prepare(grouped["screen"], receipts, (*CONTROLS, *candidates)) if grouped["screen"] else None
    selection = _selection(screen, candidates)
    winner = selection["selected"]
    if selected is not _RECONSTRUCT and selected != winner:
        raise ValueError("Recorded selection differs from reconstructed screening evidence")
    stages = {}
    if screen is not None:
        stages["screen"], samples = _samples(screen, "screen", repeats)
        del samples
    confirmation = {"verdict": "not_scheduled", "selected": winner, "strict_dominance": False, "comparisons": []}
    if grouped["confirm"]:
        if screen is None:
            raise ValueError("Confirmation requires a prior screen")
        methods = (*CONTROLS, winner) if winner is not None else CONTROLS
        confirm = _prepare(grouped["confirm"], receipts, methods)
        if (screen.blocks.keys() & confirm.blocks.keys()
                or {pin for _, pin in screen.blocks.values()} & {pin for _, pin in confirm.blocks.values()}
                or screen.trials.keys() & confirm.trials.keys()):
            raise ValueError("Screening and confirmation share an opening block or player-seed trial")
        stages["confirm"], samples = _samples(confirm, "confirm", repeats)
        confirmation = _confirmation(confirm, samples, winner)

    return {"schema": "kyu_joint_statistics_v1", "bootstrap_repeats": repeats, "selection": selection,
            "targets": {panel: {edge: target_score(panel, edge) for p, edge in CELLS if p == panel} for panel in PANELS},
            "confirmation_thresholds": {"minimum_pairs_per_cell": 8, "minimum_cohorts": 2,
                                        "minimum_minimax_gain": MIN_GAIN, "maximum_family_regression": NONINFERIOR_MARGIN,
                                        "one_sided_bonferroni_alpha": ADJUSTED_ALPHA},
            "stages": stages, "confirmation": confirmation}
