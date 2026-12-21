"""Jointly choose policy sampling and direct search frequencies on development games."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from statistics import mean

from kenggo.rank_gap_study import CONFIRM, LIGHT
import confirm_12k_study as followup
import fine_search_design as fine
from fine_search_design import BASE, key, tallies
from kyu_cross_rank_runtime import read
from kyu_joint_schedule import ROOT
from kyu_joint_statistics import RANKS
from scratch_light_design import _best_ladder


SEED_DOMAIN = "e4-wide-search-20261218-v1"
PAIRS = {"screen": 10, "refine": 40, "confirm": 200}
COUNTS = {"screen": 19_980, "refine": 10_800, "confirm": 18_400}
ARMS = (BASE, *(f"step{i}" for i in range(1, 9)))
PREVIOUS = {"path": f"runs/{CONFIRM.name}/design.json",
            "sha256": "24b2958c325da758e70a54fd99f4f92320584e8e668df0dca8f36e3a12aa9429"}
# Per-thousand changes to raw sampling and to search. Greedy takes the remainder.
STEPS = {
    "12k": ((-50, 50), (80, 100)),
    "11k": ((-40, 40), (-30, 40)),
    "10k": ((-40, 40), (-50, 50)),
    "9k": ((-40, 40), (-60, 60)),
    "8k": ((-30, 40), (-60, 60)),
    **{f"{r}k": ((20, 50), (-80, 80)) for r in range(7, 3, -1)},
    "3k": ((20, 50), (-80, 120)),
    "2k": ((20, 50), (100, 200)),
    "1k": ((20, 50), (100, 200)),
}


def recipes(prior):
    menu = {}
    for rank, (sampling, search) in STEPS.items():
        original = dict(prior["recipes"][rank][BASE])
        component = "direct8" if rank in ("3k", "2k", "1k") else "direct5"
        menu[rank] = {}
        for name, (raw, extra) in zip(ARMS, product((0, *sampling), (0, *search)), strict=True):
            values = {"raw": 0, "greedy": 0, "direct5": 0, "direct8": 0} | original
            values["raw"] += raw
            values[component] += extra
            values["greedy"] -= raw + extra
            if min(values.values()) < 0 or sum(values.values()) != 1000:
                raise ValueError("Invalid probability grid")
            menu[rank][name] = [[k, v] for k, v in values.items() if v]
    return menu


def base_slots(design, stage):
    return fine.base_slots(design, stage, pairs=PAIRS, domain=SEED_DOMAIN)


def build_design():
    from fine_openings import build_deck

    light = read(ROOT / "runs" / LIGHT.name / "design.json", fine.PRIOR_DESIGN)
    earlier = followup.prior_file("design.json")
    last = read(ROOT / PREVIOUS["path"], PREVIOUS["sha256"])
    menu = recipes(earlier)
    if {r: menu[r][BASE] for r in RANKS} != last["recipes"][BASE]:
        raise ValueError("The inherited ladder changed")
    deck = build_deck(pairs=PAIRS, additional=earlier["openings"] + last["openings"])
    deck["sources"].update(fine_design={"path": followup.PREVIOUS + "design.json",
                                        "sha256": followup.PRIOR["design.json"]}, confirmation_design=PREVIOUS)
    design = {**deck, "schema": "wide_search_design_v1", "ranks": list(RANKS), "seed_domain": SEED_DOMAIN,
              "pairs": PAIRS, "recipes": menu}
    used = fine.previous_scratch_seeds(light)
    used.update(v for phase in fine.PAIRS for s in fine.base_slots(earlier, phase) for v in s["seeds"].values())
    used.update(v for s in followup.stage_slots(last) for v in s["seeds"].values())
    seeds = [v for phase in PAIRS for s in base_slots(design, phase) for v in s["seeds"].values()]
    if len(used) != 33_688 or len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("Repeated seeds or incomplete comparison with earlier scratch schedules")
    design["seed_audit"] = {"unique_player_seeds": len(seeds), "excluded_seeds": len(used), "overlap": 0}
    return design


def stage_slots(design, stage, ladder=None):
    if stage == "screen":
        if ladder is not None:
            raise ValueError("Screening precedes both selections")
        arms = dict.fromkeys(RANKS, ARMS)
    elif not isinstance(ladder, dict) or set(ladder) != set(RANKS):
        raise ValueError("Missing rank in the saved decision")
    elif stage == "refine":
        if any(not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
               or any(a not in ARMS[1:] for a in pair) for pair in ladder.values()):
            raise ValueError("Refinement needs two distinct alternatives per rank")
        arms = {r: (BASE, *ladder[r]) for r in RANKS}
    elif stage == "confirm" and all(a in ARMS for a in ladder.values()):
        arms = {r: (BASE, ladder[r]) for r in RANKS}
    else:
        raise ValueError("Expected a single frozen ladder for confirmation")
    return fine.expand_slots(design, stage, arms, pairs=PAIRS, domain=SEED_DOMAIN, counts=COUNTS)


def _strength_changes(menu):
    result = {}
    for rank, options in menu.items():
        before = dict(options[BASE])
        for name, recipe in options.items():
            after = dict(recipe)
            x = sum(after.get(k, 0) - before.get(k, 0) for k in ("direct5", "direct8"))
            result[rank, name] = x, before.get("raw", 0) - after.get("raw", 0)
    return result


def _slopes(rows):
    """Nonnegative ridge fit of centered scores against more search and less sampling."""
    xx = zz = 10_000
    xz = xy = zy = 0
    for weight, x, z, y in rows:
        xx += weight * x * x
        xz += weight * x * z
        zz += weight * z * z
        xy += weight * x * y
        zy += weight * z * y
    determinant = xx * zz - xz * xz
    a, b = (xy * zz - zy * xz) / determinant, (zy * xx - xy * xz) / determinant
    if a >= 0 and b >= 0:
        return a, b
    # On the boundary one slope vanishes. Refit the other and keep the lower loss.
    left, right = max(Fraction(), xy / xx), max(Fraction(), zy / zz)
    return (left, Fraction()) if left * xy >= right * zy else (Fraction(), right)


def fit(cells, menu, *, include_basis_points=False):
    effects = _strength_changes(menu)
    groups = defaultdict(list)
    for cell in cells:
        cell["fitted_loss"] = None
        if not cell["eligible"]:
            continue
        panel, edge, strong, weak = key(cell)
        ranks = edge.split("-")
        x, z = effects[ranks[-1], strong]
        if weak:
            u, v = effects[ranks[0], weak]
            x, z = x - u, z - v
        n = cell["counts"]
        y = Fraction(2 * n["W"] + n["D"] + n["U"], 2 * n["N"])
        groups[panel, RANKS.index(ranks[-1])].append((cell, x, z, y))
    centers, centered = {}, {}
    for group, obs in groups.items():
        mx, mz, my = (mean(Fraction(row[i]) for row in obs) for i in (1, 2, 3))
        centers[group] = mx, mz, my
        centered[group] = [(x - mx, z - mz, y - my) for _, x, z, y in obs]
    costs = {}
    for (panel, index), obs in groups.items():
        a, b = _slopes((3 - abs(j - index), *row) for j in range(index - 2, index + 3)
                       for row in centered.get((panel, j), ()))
        mx, mz, my = centers[panel, index]
        for cell, x, z, y in obs:
            n = cell["counts"]
            line = min(1, max(0, my + a * (x - mx) + b * (z - mz)))
            estimate = (n["N"] * y + 100 * line) / (n["N"] + 100)
            loss = abs(estimate - Fraction(cell["target"])) + Fraction(n["U"], 2 * n["N"])
            costs[key(cell)] = Fraction(round(1000 * loss), 1000)
            if include_basis_points:
                cell["fitted_score_bp"] = round(10_000 * estimate)
            cell.update(fitted_loss=float(costs[key(cell)]), fitted_score=float(estimate),
                        slope_per_100_searches=float(a * 100), slope_per_100_samples=float(-b * 100))
    return costs


def _shortlist(costs):
    proposals = {}
    for rank in RANKS:
        chosen = []
        for _ in range(2):
            excluded = {("sl", rank, a, None) for a in (BASE, *chosen)}
            restricted = {k: v for k, v in costs.items() if k not in excluded}
            ladder = _best_ladder(RANKS, ARMS, restricted)["ladder"]
            chosen.append(ladder[rank] if ladder else next(a for a in ARMS[1:] if a not in chosen))
        proposals[rank] = chosen
    return proposals


def select(design, screen, *, shortlist=None, refine=None):
    if (refine is None) != (shortlist is None):
        raise ValueError("Refinement must accompany the original shortlist")
    cells, pooled = fine.development_cells(stage_slots, design, screen, shortlist, refine)
    costs = fit(pooled, design["recipes"])
    best = _best_ladder(RANKS, ARMS, costs)
    if refine is None:
        return {"stage": "screen", "ladder": _shortlist(costs) if best["ladder"] else None,
                "screen_optimum": best, "cells": cells}
    by_key = {key(c): c for c in pooled}
    for c in cells:
        c["fitted_loss"] = by_key[key(c)]["fitted_loss"]
    return {"stage": "refine", **best, "cells": cells, "pooled_cells": pooled}
