"""Compare finer settings at two levels while keeping their neighbors fixed."""

from fractions import Fraction
from itertools import product

from kenggo.rank_gap_study import LIGHT, WIDE
import confirm_12k_study as followup
import fine_search_design as fine
from fine_search_design import BASE, key, tallies
from kyu_cross_rank_runtime import read
from kyu_joint_schedule import ROOT, digest
from kyu_joint_statistics import RANKS
import wide_search_design as wide


DOMAIN = "e4-step-tune-20261221-v1"
PAIRS = {"screen": 24, "refine": 72, "confirm": 120}
REPEATS = 4
COUNTS = {"screen": 3456, "refine": 2592, "confirm": 11520}
EDGES = {"6k": ("7k-6k", "6k-5k"), "4k": ("5k-4k", "4k-3k")}
MATCHUPS = tuple(("sl", r) for r in EDGES) + tuple(("self", e) for edges in EDGES.values() for e in edges)
BANDS = {"sl": (4000, 6000), "self": (5500, 7000)}
ARMS = (BASE, *(f"step{i}" for i in range(1, 12)))
CHANGES = dict(zip(ARMS, product((0, 10, 20), (0, 20, 40, 60)), strict=True))
PRIOR = {"path": f"runs/{WIDE.name}/design.json",
         "sha256": "d9514f6b7a3da465a797c15efb356c5d016423fa142b24d984f21e78d8e75bad"}
LOCK = {"path": f"runs/{WIDE.name}/selection.json",
        "sha256": "f59f935c3c70366abb1fb32a989fcd47efcef3d953cb62070a0356bbd3dacadb"}
DEFAULT = {"path": "web/src/wide.json",
           "sha256": "aed43175690abe19d45798b79e5500b84a465609b9a9871a8316673b9da381aa"}


def recipes(default):
    menu = {}
    for rank in RANKS:
        raw, top, five, eight = default[rank]
        menu[rank] = {}
        for name, (extra, cut) in CHANGES.items():
            if rank not in EDGES and name != BASE:
                continue
            weights = (raw + extra, top + cut - extra, five - cut, eight)
            if min(weights) < 0 or sum(weights) != 1000:
                raise ValueError("Invalid move frequencies")
            components = ("raw", "greedy", "direct5", "direct8")
            menu[rank][name] = [[k, n] for k, n in zip(components, weights, strict=True) if n]
    return menu


def _prior_seeds(earlier, follow, last):
    light = read(ROOT / "runs" / LIGHT.name / "design.json", fine.PRIOR_DESIGN)
    used = fine.previous_scratch_seeds(light)
    used.update(v for stage in fine.PAIRS for s in fine.base_slots(earlier, stage) for v in s["seeds"].values())
    used.update(v for s in followup.stage_slots(follow) for v in s["seeds"].values())
    used.update(v for stage in wide.PAIRS for s in wide.base_slots(last, stage) for v in s["seeds"].values())
    return used


def repeats(stage):
    return range(REPEATS if stage == "confirm" else 1)


def build_design():
    from fine_openings import build_deck

    earlier = followup.prior_file("design.json")
    follow = read(ROOT / wide.PREVIOUS["path"], wide.PREVIOUS["sha256"])
    last = read(ROOT / PRIOR["path"], PRIOR["sha256"])
    locked = read(ROOT / LOCK["path"], LOCK["sha256"])["ladder"]
    menu = recipes(read(ROOT / DEFAULT["path"], DEFAULT["sha256"]))
    if any(menu[r][BASE] != last["recipes"][r][locked[r]] for r in RANKS):
        raise ValueError("The starting defaults differ from the wide proposal")
    reserve = {stage: PAIRS[stage] for stage in ("confirm", "screen", "refine")}
    deck = build_deck(pairs=reserve, additional=earlier["openings"] + follow["openings"] + last["openings"],
                      population_only=("screen", "refine"))
    deck["sources"].update(fine_design=last["sources"]["fine_design"], confirmation_design=wide.PREVIOUS,
                           wide_design=PRIOR, wide_selection=LOCK, play_default=DEFAULT)
    design = {**deck, "schema": "step_tune_design_v1", "ranks": list(RANKS), "seed_domain": DOMAIN,
              "recipes": menu, "pairs": PAIRS, "confirm_repeats": REPEATS}
    used = _prior_seeds(earlier, follow, last)
    seeds = [v for stage in PAIRS for repeat in repeats(stage)
             for s in fine.base_slots(design, stage, pairs=PAIRS, domain=[DOMAIN, repeat])
             if (s["panel"], s["edge"]) in MATCHUPS for v in s["seeds"].values()]
    if len(used) != 56688 or len(seeds) != 13824 or len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("Expected fresh player seeds for every trial")
    design["seed_audit"] = {"unique_player_seeds": len(seeds), "excluded_seeds": len(used), "overlap": 0}
    return design


def stage_slots(design, stage, ladder=None):
    arms = {r: (BASE,) for r in RANKS}
    if stage == "screen" and ladder is None:
        arms.update(dict.fromkeys(EDGES, ARMS))
    elif stage == "refine" and isinstance(ladder, dict) and set(ladder) == set(EDGES):
        for r, pair in ladder.items():
            if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                    or any(a not in ARMS[1:] for a in pair)):
                raise ValueError("Expected two distinct alternatives at each tuned level")
            arms[r] = (BASE, *pair)
    elif stage == "confirm" and isinstance(ladder, dict) and set(ladder) == set(RANKS):
        if any(a not in (ARMS[1:] if r in EDGES else (BASE,)) for r, a in ladder.items()):
            raise ValueError("Only 6k and 4k must change")
        arms = {r: (BASE, a) for r, a in ladder.items()}
    else:
        raise ValueError("Missing or unexpected choice for this stage")
    slots = []
    for repeat in repeats(stage):
        wave = fine.expand_slots(design, stage, arms, pairs=PAIRS, domain=[DOMAIN, repeat],
                                 counts={stage: COUNTS[stage] // len(repeats(stage))}, matchups=MATCHUPS)
        if stage == "confirm":
            for slot in wave:
                slot["id"] += f"--r{repeat}"
        slots.extend(wave)
    return sorted(slots, key=lambda s: (s["opening"], digest([DOMAIN, "order", s["id"]])))


def rank_options(cells, rank):
    a, b = EDGES[rank]
    by_key = {key(c): c for c in cells if c["eligible"]}
    ranked = []
    for arm in ARMS:
        keys = [("sl", rank, arm, None), ("self", a, arm, BASE), ("self", b, BASE, arm)]
        if not all(k in by_key for k in keys):
            continue
        outside, scores = 0, []
        for k in keys:
            c = by_key[k]
            point = c["fitted_score_bp"]
            radius = round(Fraction(5000 * c["counts"]["U"], c["counts"]["N"]))
            lo, hi = BANDS[k[0]]
            outside += max(0, lo - point + radius) + max(0, point + radius - hi)
            scores.append(point)
        ranked.append((outside, abs(scores[1] - scores[2]), sum(CHANGES[arm]), ARMS.index(arm), arm))
    return [{"arm": arm, "outside_bp": out, "imbalance_bp": gap, "change_per_1000": change}
            for out, gap, change, _, arm in sorted(ranked)]


def select(design, screen, *, shortlist=None, refine=None):
    if (refine is None) != (shortlist is None):
        raise ValueError("Refinement must follow the original shortlist")
    cells, pooled = fine.development_cells(stage_slots, design, screen, shortlist, refine)
    wide.fit(pooled, design["recipes"], include_basis_points=True)
    order = {r: rank_options(pooled, r) for r in EDGES}
    alternatives = {r: [c["arm"] for c in options if c["arm"] != BASE] for r, options in order.items()}
    need = 2 if refine is None else 1
    valid = all(len(alternatives[r]) >= need and len(order[r]) > len(alternatives[r]) for r in EDGES)
    result = {"cells": cells, "ranking": order, "reason": "selected" if valid else "insufficient_eligible_rules"}
    if refine is None:
        picks = {r: arms[:2] for r, arms in alternatives.items()} if valid else None
        return {**result, "stage": "screen", "ladder": picks}
    by_key = {key(c): c for c in pooled}
    for c in cells:
        c["fitted_loss"] = by_key[key(c)]["fitted_loss"]
    ladder = {r: alternatives[r][0] if r in EDGES else BASE for r in RANKS} if valid else None
    return {**result, "stage": "refine", "ladder": ladder, "pooled_cells": pooled}
