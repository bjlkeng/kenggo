"""Pointwise match estimates, screening decisions and fresh per-rank confirmation."""

from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
import math

import numpy as np

from kenggo.match_statistics import COLORS, _bootstrap_settings, _interval, _resample_means


ALPHA = .05
RESAMPLES = 10_000
PARITY_BAND = (.40, .60)
SCREEN_TOLERANCE = Fraction(1, 20)
MIN_CONFIRMATION_PAIRS = 20
INTERPRETATION = (
    "Intervals are pointwise for each fixed engine matchup. Screening compares many settings. "
    "Only a separate, fresh confirmation sample assesses the selected setting at each rank. "
    "The intervals give no simultaneous guarantee across ranks and no human-rank calibration."
)
_SCORES = {"W": (1., 1.), "L": (0., 0.), "D": (.5, .5), "U": (0., 1.)}


def _rows(pairs):
    rows = []
    for pair in pairs:
        if not isinstance(pair, Mapping) or not pair.keys() <= set(COLORS):
            raise ValueError("Each scheduled pair contains the learned player's B and W outcomes")
        row = tuple(pair.get(color) for color in COLORS)
        if any(result is not None and (not isinstance(result, str) or result not in _SCORES)
               for result in row):
            raise ValueError("Use W, L, D, U or an absent slot for every scheduled game")
        rows.append(row)
    return rows


def _endpoints(rows):
    return np.asarray([[_SCORES[r if r is not None else "U"] for r in pair] for pair in rows],
                      dtype=np.float64).reshape(len(rows), 2, 2)


def _tally(outcomes):
    counts = Counter(outcomes)
    wins, losses, draws = (counts[r] for r in ("W", "L", "D"))
    missing = counts[None]
    unknown = counts["U"] + missing
    resolved = wins + losses + draws
    n = resolved + unknown
    points = wins + .5 * draws
    return {"counts": {"N": n, "W": wins, "L": losses, "D": draws, "U": unknown, "missing": missing},
            "score_bounds": [points / n, (points + unknown) / n] if n else None,
            "resolved_games": resolved, "resolved_fraction": resolved / n if n else None,
            "resolved_score": points / resolved if resolved else None}


def _limits(points, values, draws, difference=False):
    return _interval(points, draws, np.all(values == values[0], axis=0),
                     weight_squares=1 / len(values), width=2 if difference else 1,
                     alpha=ALPHA, limits=(-1 if difference else 0, 1))


def _distance(counts):
    n = counts["N"]
    if not n:
        return None
    lower = 2 * counts["W"] + counts["D"]
    upper = lower + 2 * counts["U"]
    return Fraction(max(abs(lower - n), abs(upper - n)), 2 * n)


def cell_summary(pairs, bootstrap_seed):
    """Count every scheduled slot. Omitted colors and explicit None count as missing U."""
    _bootstrap_settings(bootstrap_seed, RESAMPLES, ALPHA)
    rows = _rows(pairs)
    all_games = _tally(r for row in rows for r in row)
    by_color = {color: _tally(row[i] for row in rows) for i, color in enumerate(COLORS)}
    scores = _endpoints(rows)
    if rows:
        values = np.concatenate((scores.mean(axis=1, keepdims=True), scores), axis=1)
        samples = _resample_means(values, np.random.default_rng(bootstrap_seed), RESAMPLES)
        for i, summary in enumerate((all_games, by_color["B"], by_color["W"])):
            summary.update(_limits(summary["score_bounds"], values[:, i, :], samples[:, i, :]))
    else:
        for summary in (all_games, *by_color.values()):
            summary.update(interval=None, interval_methods=[])
    distance = _distance(all_games["counts"])
    return {**all_games, "pairs": len(rows), "by_color": by_color,
            "worst_distance": float(distance) if distance is not None else None,
            "bootstrap_seed": bootstrap_seed, "resamples": RESAMPLES, "alpha": ALPHA,
            "exploratory": len(rows) < MIN_CONFIRMATION_PAIRS}


def paired_difference(candidate_pairs, control_pairs, bootstrap_seed):
    """Compare outcomes in common frozen seed order, resampling each two-color block intact."""
    _bootstrap_settings(bootstrap_seed, RESAMPLES, ALPHA)
    candidate, control = _rows(candidate_pairs), _rows(control_pairs)
    if len(candidate) != len(control):
        raise ValueError("A paired comparison requires the same scheduled seed blocks")
    gains = {"pairs": len(candidate), "bootstrap_seed": bootstrap_seed, "resamples": RESAMPLES,
             "alpha": ALPHA}
    if not candidate:
        return {**gains, "gain_bounds": None, "interval": None, "interval_methods": []}
    values = _endpoints(candidate).mean(axis=1) - _endpoints(control).mean(axis=1)[:, ::-1]
    points = values.mean(axis=0).tolist()
    samples = _resample_means(values, np.random.default_rng(bootstrap_seed), RESAMPLES)
    return {**gains, "gain_bounds": points, **_limits(points, values, samples, difference=True)}


def _exclusions(cell):
    if cell is None or not cell["pairs"]:
        return ["no_scheduled_pairs"]
    counts = cell["counts"]
    reasons = []
    # Only the evidence reader can distinguish a verified unresolved ending from a failed worker.
    if cell.get("eligible") is not True:
        reasons.append("integrity_not_verified")
    if counts["missing"]:
        reasons.append("missing_games")
    if 10 * counts["U"] > counts["N"]:
        reasons.append("over_10_percent_unresolved")
    return reasons


def choose_arm(cells, agreement, arm_order):
    """Screen matched cells. Set cell['eligible'] after independently verifying schedule and evidence."""
    order = list(arm_order)
    if (not order or any(not isinstance(a, str) or not a for a in order)
            or len(set(order)) != len(order) or set(cells) - set(order) or set(agreement) - set(order)):
        raise ValueError("Screen only unique arms from the frozen cost order")
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not math.isfinite(v) or not 0 <= v <= 1) for v in agreement.values()):
        raise ValueError("Human agreement must be a fraction or unavailable")
    reasons = {a: _exclusions(cells.get(a)) for a in order}
    eligible = [a for a in order if not reasons[a]]
    if len({cells[a]["pairs"] for a in eligible}) > 1:
        raise ValueError("Eligible screening arms must share the same number of seed blocks")
    distances = {a: _distance(cells[a]["counts"]) if cells.get(a) is not None else None for a in order}
    shortlist = []
    selected = None
    rule = "no_eligible_arm"
    if eligible:
        limit = min(distances[a] for a in eligible) + SCREEN_TOLERANCE
        shortlist = [a for a in eligible if distances[a] <= limit]
        selected = shortlist[0]
        if len(shortlist) == 1:
            rule = "closest_to_half"
        elif all(agreement.get(a) is not None for a in shortlist):
            selected = max(shortlist, key=lambda a: agreement[a])
            rule = "human_agreement_then_frozen_cost_order"
        else:
            rule = "frozen_cost_order_without_complete_agreement"
    fallback = selected is None and "greedy" in order
    return {"selected": selected, "confirmation_arm": "greedy" if fallback else selected, "fallback": fallback,
            "eligible": eligible, "shortlist": shortlist, "reasons": reasons, "tie_break": rule,
            "distances": {a: float(d) if d is not None else None for a, d in distances.items()}}


def confirmation_verdict(selection, cell):
    """Classify only a fresh, rank-matched confirmation cell bound to the frozen selection by the caller."""
    arm = selection["confirmation_arm"]
    if selection["fallback"]:
        if selection["selected"] is not None or arm != "greedy":
            raise ValueError("Only the predeclared greedy diagnostic may replace an empty selection")
    elif arm != selection["selected"]:
        raise ValueError("Fresh confirmation must evaluate the arm selected during screening")
    if cell is not None and "arm" in cell and cell["arm"] != arm:
        raise ValueError("The confirmation cell uses a different arm from the frozen selection")
    exclusions = _exclusions(cell)
    if arm is None or exclusions:
        status, reason = "unavailable", "No eligible fresh confirmation evidence."
    elif selection["fallback"]:
        status, reason = "diagnostic_fallback", "No arm passed screening. The fallback supplies diagnostic evidence."
    elif cell["pairs"] < MIN_CONFIRMATION_PAIRS:
        status, reason = "inconclusive", "Fewer than 20 independent confirmation pairs were scheduled."
    else:
        low, high = cell["interval"]
        if PARITY_BAND[0] <= low <= high <= PARITY_BAND[1]:
            status, reason = "supported", "The full fresh 95% interval lies in the 40–60% parity band."
        elif high < PARITY_BAND[0]:
            status, reason = "too_weak", "The full fresh 95% interval lies below the 40–60% target."
        elif low > PARITY_BAND[1]:
            status, reason = "too_strong", "The full fresh 95% interval lies above the 40–60% target."
        else:
            status, reason = "inconclusive", "The fresh 95% interval crosses a boundary of the 40–60% target."
    return {"status": status, "recommended": arm if status == "supported" else None,
            "reason": reason, "exclusions": exclusions}
