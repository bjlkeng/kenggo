"""Select local changes in search frequency using two disjoint development stages."""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from statistics import mean

from kenggo.go import opponent
from kenggo.rank_gap_study import LIGHT
from kyu_cross_rank_runtime import read
from kyu_joint_game import JointGameWorker, validate_slot
from kyu_joint_schedule import ROOT, digest, make_slots
from kyu_joint_statistics import CELLS, RANKS, _result
from scratch_light_design import _base_slots, _best_ladder, _cell

PRIOR_DESIGN = "0206f2a0c1315a65ad31e9c61b2b26680573558687ce9ab2452377bb68bdcb87"
SEED_DOMAIN = "e4-fine-search-20261215-v1"
PAIRS = {"screen": 16, "refine": 32, "confirm": 100}
COUNTS = {"screen": 4704, "refine": 4352, "confirm": 9200}
BASE = "incumbent"
# Signed changes in searches per thousand moves, in preference order.
STEPS = {"12k": (20, 50, 100, 150, 200), "11k": (-25, -50), "10k": (-40, 40),
         "9k": (-40, -80), "8k": (-40, -80), "7k": (-40, -80), "6k": (-40, 40),
         "5k": (-40, -80), "4k": (-40, 40), "3k": (50, 100), "2k": (50, 100), "1k": (50, 100)}
ARMS = (BASE, "step1", "step2", "step3", "step4", "step5")


def recipes(prior):
    menu = {}
    for rank, changes in STEPS.items():
        original = prior["recipes"][rank][BASE]
        menu[rank] = {BASE: original}
        search = "direct8" if rank in ("3k", "2k", "1k") else "direct5"
        for name, change in zip(ARMS[1:], changes):
            adjusted = dict(original)
            adjusted["greedy"] -= change
            adjusted[search] = adjusted.get(search, 0) + change
            menu[rank][name] = [[key, value] for key, value in adjusted.items()]
    return menu


def base_slots(design, stage, *, pairs=PAIRS, domain=SEED_DOMAIN):
    deck = [o for o in design["openings"] if o["stage"] == stage]
    if len(deck) != pairs[stage]:
        raise ValueError("Wrong opening count")
    # The common scheduler uses one pre-confirmation phase. Namespace each draw separately.
    phase = "confirm" if stage == "confirm" else "screen"
    protocol = {"controls": [BASE], "candidate_order": [], "seed_domain": [domain, stage],
                "screen_pairs": [0 if stage == "confirm" else pairs[stage]], "confirm_pairs": [pairs["confirm"]]}
    control = {r: design["recipes"][r][BASE] for r in RANKS}
    inputs = {"openings": [None, None, *deck], "recipes": {BASE: control}, "protocol": protocol}
    slots = make_slots(inputs, phase, [BASE], pairs[stage])
    for s in slots:
        s.update(stage=stage, id=stage + s["id"][len(phase):])
    return slots


def previous_scratch_seeds(prior):
    previous = [s for stage in prior["pairs"] for s in _base_slots(prior, stage)]
    scratch = prior["sources"]["joint_freeze"]
    previous += make_slots(read(ROOT / scratch["path"], scratch["sha256"]), "confirm", ["direct_light"], 50, offset=4)
    return {v for s in previous for v in s["seeds"].values()}


def build_design():
    from fine_openings import build_deck
    prior = read(ROOT / "runs" / LIGHT.name / "design.json", PRIOR_DESIGN)
    design = {**build_deck(), "schema": "fine_search_design_v1", "prior_design_sha256": PRIOR_DESIGN,
              "ranks": list(RANKS), "seed_domain": SEED_DOMAIN, "pairs": PAIRS, "recipes": recipes(prior),
              "changes_per_1000": {r: [0, *steps] for r, steps in STEPS.items()}}
    used = previous_scratch_seeds(prior)
    seeds = [v for stage in PAIRS for s in base_slots(design, stage) for v in s["seeds"].values()]
    if len(seeds) != len(set(seeds)) or used.intersection(seeds):
        raise ValueError("Player seeds overlap across blocks or with earlier scratch games")
    design["seed_audit"] = {"unique_player_seeds": len(seeds), "excluded_seeds": len(used), "overlap": 0}
    return design


def stage_slots(design, stage, ladder=None):
    menu = design["recipes"]
    if stage == "screen":
        if ladder is not None:
            raise ValueError("Screen has no selection")
        arms = {r: ARMS[:len(menu[r])] for r in RANKS}
    else:
        if (not ladder or set(ladder) != set(RANKS) or any(ladder[r] not in menu[r] for r in RANKS)
                or stage == "refine" and BASE in ladder.values()):
            raise ValueError("Expected one valid choice per rank for this stage")
        arms = {r: (BASE, ladder[r]) for r in RANKS}

    return expand_slots(design, stage, arms, pairs=PAIRS, domain=SEED_DOMAIN, counts=COUNTS)


def expand_slots(design, stage, arms, *, pairs, domain, counts, matchups=CELLS):
    """Cross all retained development rules, then compare only the two locked ladders."""
    menu = design["recipes"]
    options = JointGameWorker.options_for_game()
    slots = []
    for base in base_slots(design, stage, pairs=pairs, domain=domain):
        if (base["panel"], base["edge"]) not in matchups:
            continue
        strong, weak, side = (base[k] for k in ("stronger", "weaker", "stronger_color"))
        sl = base["panel"] == "sl"
        if stage == "confirm":
            combos = [(BASE, BASE, None if sl else BASE), ("locked", arms[strong][1], None if sl else arms[weak][1])]
        else:
            combos = [(f"c{i}{j}", a, b) for (i, a), (j, b) in
                      product(enumerate(arms[strong]), enumerate((None,) if sl else arms[weak]))]
        for method, a, b in combos:
            slot = {**base, "id": base["id"].replace("--incumbent--", f"--{method}--", 1),
                    "method": method, "strong_arm": a, "weak_arm": b,
                    "recipes": {side: menu[strong][a], opponent(side): None if sl else menu[weak][b]}}
            validate_slot(slot, options)
            slots.append(slot)
    if len(slots) != counts[stage] or len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Repeated or missing search assignment")
    return sorted(slots, key=lambda s: (s["opening"], digest([domain, "order", s["id"]])))


def key(row):
    return tuple(row[k] for k in ("panel", "edge", "strong_arm", "weak_arm"))


def tallies(slots, rows):
    samples = defaultdict(lambda: defaultdict(list))
    if len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Duplicate slot")
    for s, row in zip(slots, rows, strict=True):
        if row["id"] != s["id"]:
            raise ValueError("Row does not match its slot")
        samples[key(s)][s["stronger_color"]].append(_result(row))
    return [_cell(*k, samples[k])[0] for k in sorted(samples)]


def change(rank, arm):
    return 0 if arm == BASE else STEPS[rank][ARMS.index(arm) - 1]


def fit(cells):
    """Shrink noisy scores toward a local response curve without shrinking unresolved widths."""
    groups = defaultdict(list)
    for cell in cells:
        cell["fitted_loss"] = None
        if not cell["eligible"]:
            continue
        panel, edge, strong, weak = key(cell)
        ranks = edge.split("-")
        x = change(ranks[-1], strong) - (change(ranks[0], weak) if weak else 0)
        n = cell["counts"]
        y = Fraction(2 * n["W"] + n["D"] + n["U"], 2 * n["N"])
        groups[panel, edge].append((cell, x, y))
    centers = {}
    for group, obs in groups.items():
        centers[group] = (mean(Fraction(x) for _, x, _ in obs), mean(y for _, _, y in obs))
    costs = {}
    for (panel, edge), obs in groups.items():
        xy, xx = 0, 100**2
        for group, others in groups.items():
            distance = abs(CELLS.index((panel, edge)) - CELLS.index(group))
            if group[0] != panel or distance > 2:
                continue
            mx, my = centers[group]
            for _, x, y in others:
                xy += (3 - distance) * (x - mx) * (y - my)
                xx += (3 - distance) * (x - mx)**2
        slope = max(Fraction(), xy / xx)
        mx, my = centers[panel, edge]
        for cell, x, y in obs:
            n = cell["counts"]
            line = min(1, max(0, my + slope * (x - mx)))
            estimate = (y + line) / 2
            loss = abs(estimate - Fraction(cell["target"])) + Fraction(n["U"], 2 * n["N"])
            costs[key(cell)] = Fraction(round(1000 * loss), 1000)
            cell.update(fitted_loss=float(costs[key(cell)]), fitted_score=float(estimate),
                        slope_per_100_searches=float(slope * 100))
    return costs


def development_cells(schedule, design, screen, shortlist, refine):
    """Check original assignments before pooling any retained cells across stages."""
    for stage, data, picks in (("screen", screen, None), ("refine", refine, shortlist)):
        if data is None:
            continue
        slots, rows = data
        if (slots != schedule(design, stage, picks) or len(rows) != len(slots)
                or any(r["reason"] == "not_started" for r in rows)):
            raise ValueError("Selection requires the full original development schedule")
    cells = tallies(*(screen if refine is None else refine))
    if refine is None:
        pooled = cells
    else:
        allowed = {key(c): c["eligible"] for c in cells}
        first = {key(c): c["eligible"] for c in tallies(*screen)}
        pooled = [c for c in tallies(screen[0] + refine[0], screen[1] + refine[1]) if key(c) in allowed]
        for c in pooled:
            c["eligible"] = c["eligible"] and allowed[key(c)] and first[key(c)]
    return cells, pooled


def select(design, screen, *, shortlist=None, refine=None):
    """Rank alternatives without reading any confirmation evidence."""
    phase = "screen" if refine is None else "refine"
    cells, pooled = development_cells(stage_slots, design, screen, shortlist, refine)
    costs = fit(pooled)
    best = _best_ladder(RANKS, ARMS, costs)
    if phase == "screen":
        proposals = {}
        for r in RANKS:
            constrained = {k: v for k, v in costs.items() if k != ("sl", r, BASE, None)}
            alternative = _best_ladder(RANKS, ARMS, constrained)["ladder"]
            proposals[r] = alternative[r] if alternative else ARMS[1]
        return {"stage": phase, "ladder": proposals if best["ladder"] else None,
                "screen_optimum": best, "cells": cells}
    by_key = {key(c): c for c in pooled}
    for c in cells:
        c["fitted_loss"] = by_key[key(c)]["fitted_loss"]
    return {"stage": phase, **best, "cells": cells, "pooled_cells": pooled}
