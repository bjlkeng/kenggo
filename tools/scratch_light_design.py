"""Freeze exposed development openings and select one scratch-policy ladder from screening."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import lcm

import numpy as np

from kenggo.go import Game, PASS, opponent
from kyu_cross_rank_runtime import fingerprint, read
from kyu_cross_rank_statistics import counts
from kyu_joint_game import JointGameWorker, validate_slot
from kyu_joint_schedule import IDENTITIES, ROOT, digest, make_slots
from kyu_joint_statistics import CELLS, COLORS, RANKS, _result, target_score
from kyu_selfplay_openings import PLIES, SAMPLE, SCOPES, dihedral_key


ARMS = ("incumbent", "soft", "top", "five", "eight")
PAIRS = {"screen": 16, "confirm": 100}
DECK_DOMAIN = "scratch-light-development-openings-20261213-v1"
SEED_DOMAIN = "scratch-light-paired-players-20261213-v1"
SCRATCH_FREEZE = {
    "path": "runs/e2-rank-gap-scratch-2026-12-13/matches/freeze.json",
    "sha256": "dfa58dded8188f945eb7db28831549d277cd8cfb7aa8e44f1c6cb9987449f8ca",
}
PRIOR_JOINT = {
    "path": "runs/e4-joint-calibration-2026-12-10-resume/publication/summary-v3.json",
    "sha256": "54ef62986e777b9196d66669f4d93d3b4808d09aff9ef284a53e3fa00aa204cf",
}


def _read_ref(ref):
    return read(ROOT / ref["path"], ref["sha256"])


def _recipes(incumbent):
    return {rank: {
        "incumbent": incumbent[rank],
        "soft": [["raw", 400], ["greedy", 600]],
        "top": [["greedy", 1000]],
        "five": [["greedy", 500], ["direct5", 500]],
        "eight": [["greedy", 150], ["direct8", 850]],
    } for rank in RANKS}


def _assessment_openings(manifest, actions, scope):
    role = scope.removesuffix("_komi13")
    rows = manifest["rows"]
    if (scope not in SCOPES or manifest["role"] != role or manifest["purpose"] != "assessment"
            or manifest["version"] != "history_diagnostic_v1" or manifest["fixture_only"]
            or actions.shape != (len(rows),) or not np.issubdtype(actions.dtype, np.integer)):
        raise ValueError("Expected aligned move labels from the exposed 6.5-komi development assessment")
    prefixes = defaultdict(dict)
    for index, row in enumerate(rows):
        if row["role"] != role or row["komi_halfpoints"] != 13:
            raise ValueError("Assessment contains a different role or komi")
        if row["ply"] > PLIES:
            continue
        source, ply = row["source_url"], row["ply"]
        if ply in prefixes[source] or row["row_key"] != digest([source, ply]):
            raise ValueError("Repeated or misidentified opening move")
        prefixes[source][ply] = (row, int(actions[index]))

    openings = []
    for source, moves in prefixes.items():
        # The ninth observation authenticates the position after the eight source moves.
        if set(moves) != set(range(PLIES + 1)):
            continue
        prefix = [moves[i][1] for i in range(PLIES)]
        if any(not 0 <= action < PASS for action in prefix):
            continue
        first = moves[0][0]
        game = Game.new(komi_halfpoints=13)
        for ply in range(PLIES + 1):
            row, action = moves[ply]
            if (row["state_sha256"] != game.snapshot or row["mover"] != game.position.to_play
                    or row["sgf_sha256"] != first["sgf_sha256"]
                    or row["canonical_sha256"] != first["canonical_sha256"]):
                raise ValueError("Opening does not replay its exposed source position")
            if ply < PLIES:
                game = game.play(row["mover"], action)
        openings.append({"cohort": scope, "actions": prefix, "snapshot": game.snapshot,
                         "d4_sha256": digest(dihedral_key(prefix)), "source_id_sha256": digest(source),
                         "sgf_sha256": first["sgf_sha256"], "canonical_sha256": first["canonical_sha256"]})
    return openings


def _deal(candidates, historical, used):
    seen = {key: {row[key] for row in used} for key in IDENTITIES}
    by_source = {row["source_id_sha256"]: row for row in candidates}
    fields = ("cohort", "actions", "snapshot", *IDENTITIES)
    known = {}
    for old in historical:
        source = old["source_id_sha256"]
        if source not in by_source or any(old[k] != by_source[source][k] for k in fields):
            raise ValueError("Historical opening differs from the exposed development moves")
        known[source] = old["opening"]
    # Among fresh prefixes, prefer previously frozen deck entries, then use the seeded source order.
    ordered = sorted(candidates, key=lambda row: (row["source_id_sha256"] not in known,
                                                  digest([DECK_DOMAIN, row["cohort"], row["source_id_sha256"]])))
    streams = {scope: iter([row for row in ordered if row["cohort"] == scope]) for scope in SCOPES}
    deck = []
    for stage, pairs in PAIRS.items():
        for i in range(pairs):
            scope = SCOPES[i % len(SCOPES)]
            for row in streams[scope]:
                if all(row[key] not in seen[key] for key in IDENTITIES):
                    break
            else:
                raise ValueError(f"Insufficient unused openings in {scope}")
            for key in IDENTITIES:
                seen[key].add(row[key])
            deck.append({**row, "opening": len(deck) + 1, "stage": stage,
                         "prior_joint_opening": known.get(row["source_id_sha256"])})
    return deck


def build_design():
    scratch = _read_ref(SCRATCH_FREEZE)
    joint = _read_ref(scratch["old_freeze"])
    prior_schedule = _read_ref(scratch["old_schedule"])
    old_slots = make_slots(joint, "confirm", ["direct_light"], 50, offset=4)
    if (scratch["method"] != "direct_light" or prior_schedule["slots"] != [s["id"] for s in old_slots]
            or digest(old_slots) != scratch["slots_sha256"]):
        raise ValueError("Earlier scratch assignments differ from the frozen light-direct schedule")

    joint_ref = {"path": "runs/e4-joint-calibration-2026-12-06/deck.json", "sha256": joint["deck_sha256"]}
    joint_deck = _read_ref(joint_ref)
    first_deck = _read_ref(joint_deck["old_deck"])
    earlier = _read_ref(PRIOR_JOINT)
    if (joint_deck["sample"] != SAMPLE or first_deck["source_sample"] != SAMPLE
            or earlier["freeze_sha256"] != scratch["old_freeze"]["sha256"]
            or joint_deck["openings"] != joint["openings"]):
        raise ValueError("Earlier schedules and opening decks do not have the same provenance")
    used_indices = {s["opening"] for s in old_slots}
    for row in earlier["original_games"]:
        used_indices.add(int(row["id"].split("--")[-2].removeprefix("o")))
    used = [row for row in joint["openings"] if row["opening"] in used_indices]
    if len(used) != len(used_indices):
        raise ValueError("Prior schedule points outside its opening deck")
    used += first_deck["openings"]

    sample = _read_ref(SAMPLE)
    if set(sample["assessment_manifests"]) != set(SCOPES):
        raise ValueError("Expected exactly the two exposed development assessments")
    candidates, assessments = [], {}
    for scope in SCOPES:
        manifest_ref = sample["assessment_manifests"][scope]
        manifest = _read_ref(manifest_ref)
        arrays_ref = manifest["arrays"]
        array_path = ROOT / arrays_ref["path"]
        if fingerprint(array_path) != arrays_ref["sha256"]:
            raise ValueError("Development action labels differ from their pin")
        with np.load(array_path, allow_pickle=False) as arrays:
            candidates.extend(_assessment_openings(manifest, arrays["action"], scope))
        assessments[scope] = {"manifest": manifest_ref, "arrays": arrays_ref}

    deck = _deal(candidates, joint["openings"] + first_deck["openings"], used)
    design = {
        "schema": "scratch_light_design_v1", "ranks": list(RANKS), "arm_order": list(ARMS),
        "pairs": dict(PAIRS), "deck_domain": DECK_DOMAIN, "seed_domain": SEED_DOMAIN,
        "sources": {"scratch_freeze": SCRATCH_FREEZE, "joint_freeze": scratch["old_freeze"],
                    "scratch_schedule": scratch["old_schedule"], "prior_joint": PRIOR_JOINT,
                    "joint_deck": joint_ref, "original_deck": joint_deck["old_deck"],
                    "development_sample": SAMPLE, "assessments": assessments},
        "opening_audit": {
            "available_prefixes": dict(Counter(o["cohort"] for o in candidates)),
            "excluded_prior_blocks": len(used), "prior_scratch_blocks": len({s["opening"] for s in old_slots}),
            "selected_by_stage": {stage: dict(Counter(o["cohort"] for o in deck if o["stage"] == stage))
                                  for stage in PAIRS},
        },
        "openings": deck, "deck_sha256": digest(deck), "recipes": _recipes(joint["recipes"]["direct_light"]),
    }
    earlier_seeds = {seed for slot in old_slots for seed in slot["seeds"].values()}
    new_seeds = set()
    for stage, pairs in PAIRS.items():
        seeds = {seed for slot in _base_slots(design, stage) for seed in slot["seeds"].values()}
        if len(seeds) != pairs * len(CELLS) * 4 or seeds & (earlier_seeds | new_seeds):
            raise ValueError("An independent player seed is repeated across games or studies")
        new_seeds.update(seeds)
    design["seed_audit"] = {"independent_player_seeds": len(new_seeds),
                            "prior_scratch_player_seeds": len(earlier_seeds), "overlap": 0}
    return design


def _base_slots(design, stage):
    incumbent = {rank: design["recipes"][rank]["incumbent"] for rank in RANKS}
    # The joint scheduler reserves the first two deck positions for probes.
    joint = {"openings": [None, None, *design["openings"]], "recipes": {"incumbent": incumbent},
             "protocol": {"seed_domain": design["seed_domain"], "controls": ["incumbent"],
                          "candidate_order": [], "screen_pairs": [PAIRS["screen"]],
                          "confirm_pairs": [PAIRS["confirm"]]}}
    return make_slots(joint, stage, ["incumbent"], PAIRS[stage])


def _stage_slots(design, stage, ladder):
    rank_recipes = design["recipes"]
    options = JointGameWorker.options_for_game()
    slots = []
    for base in _base_slots(design, stage):
        panel, stronger, weaker = (base[k] for k in ("panel", "stronger", "weaker"))
        color = base["stronger_color"]
        if stage == "screen":
            choices = [(strong if weak is None else f"{weak}_{strong}", strong, weak)
                       for strong, weak in product(ARMS, (None,) if panel == "sl" else ARMS)]
        else:
            choices = [("incumbent", "incumbent", None if panel == "sl" else "incumbent"),
                       ("locked", ladder[stronger], None if panel == "sl" else ladder[weaker])]
        for method, strong, weak in choices:
            slot = {**base, "id": base["id"].replace("--incumbent--", f"--{method}--", 1),
                    "method": method, "strong_arm": strong, "weak_arm": weak,
                    "recipes": {color: rank_recipes[stronger][strong],
                                opponent(color): None if weak is None else rank_recipes[weaker][weak]}}
            validate_slot(slot, options)
            slots.append(slot)
    return sorted(slots, key=lambda s: (s["opening"], digest([design["seed_domain"], "order", s["id"]])))


def screen_slots(design):
    return _stage_slots(design, "screen", None)


def confirm_slots(design, ladder):
    if ladder is None:
        return []
    if set(ladder) != set(RANKS) or any(arm not in ARMS for arm in ladder.values()):
        raise ValueError("Confirmation requires one locked arm at every rank")
    return _stage_slots(design, "confirm", ladder)


def _cell(panel, edge, strong, weak, by_color):
    games = [r for color in COLORS for r in by_color[color]]
    tally = counts(games)
    n = tally["N"]
    target = Fraction(target_score(panel, edge))
    lo = Fraction(2 * tally["W"] + tally["D"], 2 * n)
    hi = lo + Fraction(tally["U"], n)
    loss = max(abs(target - lo), abs(target - hi))
    failures = []
    if 2 * (n - tally["U"]) <= n:
        failures.append("at_most_half_resolved")
    if 5 * tally["U"] > n:
        failures.append("over_20_percent_unresolved")
    if 20 * (n - tally["verified"]) > n:
        failures.append("over_5_percent_unverified")
    unresolved = Counter(r["reason"] for r in games if r["outcome"] == "U")
    nearest = max(0, lo - target, target - hi)
    detail = {"panel": panel, "edge": edge, "strong_arm": strong, "weak_arm": weak,
              "target": float(target), "counts": tally, "by_color": {c: counts(by_color[c]) for c in COLORS},
              "pairs": n // 2, "unresolved_reasons": dict(sorted(unresolved.items())),
              "score_bounds": [float(lo), float(hi)], "distance_bounds": [float(nearest), float(loss)],
              "loss": float(loss), "eligible": not failures, "quality_failures": failures}
    return detail, loss


def _best_ladder(ranks, arms, losses):
    """For each last arm and exact SL loss sum, retain the best adjacent loss and tie breakers."""
    scale = lcm(*(v.denominator for v in losses.values()))
    cost = {key: v.numerator * (scale // v.denominator) for key, v in losses.items()}
    states = {}
    for i, arm in enumerate(arms):
        sl = cost.get(("sl", ranks[0], arm, None))
        if sl is not None:
            states[arm, sl] = (0, int(arm != "incumbent"), (i,))
    for weak_rank, strong_rank in zip(ranks, ranks[1:]):
        next_states = {}
        for (weak, sl), (adjacent, changes, path) in states.items():
            for i, strong in enumerate(arms):
                node = cost.get(("sl", strong_rank, strong, None))
                edge = cost.get(("self", f"{weak_rank}-{strong_rank}", strong, weak))
                if node is None or edge is None:
                    continue
                key = (strong, sl + node)
                candidate = (adjacent + edge, changes + (strong != "incumbent"), (*path, i))
                if key not in next_states or candidate < next_states[key]:
                    next_states[key] = candidate
        states = next_states
    if not states:
        return {"ladder": None, "panel_losses": None, "minimax_loss": None, "mean_loss": None,
                "deviations": None, "reason": "no_eligible_ladder"}

    nr, ne = len(ranks), len(ranks) - 1

    def order(state):
        (_, sl), (adjacent, changes, path) = state
        return (max(sl * ne, adjacent * nr), sl * ne + adjacent * nr, changes, path)

    (_, sl), (adjacent, changes, path) = min(states.items(), key=order)
    panels = {"sl": Fraction(sl, scale * nr), "self": Fraction(adjacent, scale * ne)}
    return {"ladder": {rank: arms[i] for rank, i in zip(ranks, path, strict=True)},
            "panel_losses": {k: float(v) for k, v in panels.items()},
            "minimax_loss": float(max(panels.values())), "mean_loss": float(sum(panels.values()) / 2),
            "deviations": changes, "reason": "minimum_eligible_screen_loss"}


def select(design, screen, rows):
    expected = screen_slots(design)
    if len(screen) != len(expected) or {s["id"]: s for s in screen} != {s["id"]: s for s in expected}:
        raise ValueError("Selection requires exactly the complete frozen screen")
    records = {}
    items = rows.items() if isinstance(rows, dict) else ((r["id"], r) for r in rows)
    for key, row in items:
        if key in records or row.get("id", key) != key:
            raise ValueError("Repeated or mismatched result ID")
        records[key] = row
    if records.keys() - {s["id"] for s in expected}:
        raise ValueError("Selection received a result outside the screen")
    samples = defaultdict(lambda: defaultdict(list))
    for slot in expected:
        key = (slot["panel"], slot["edge"], slot["strong_arm"], slot["weak_arm"])
        samples[key][slot["stronger_color"]].append(_result(records.get(slot["id"])))
    cells, eligible = [], {}
    for panel, edge in CELLS:
        for strong, weak in product(ARMS, (None,) if panel == "sl" else ARMS):
            key = (panel, edge, strong, weak)
            cell, loss = _cell(*key, samples[key])
            cells.append(cell)
            if cell["eligible"]:
                eligible[key] = loss
    complete = len(records) == len(expected) and all(r["reason"] != "not_started" for r in records.values())
    result = _best_ladder(RANKS, ARMS, eligible if complete else {})
    if not complete:
        result["reason"] = "incomplete_screen"
    ladder = result["ladder"]
    return {"schema": "scratch_light_selection_v1", **result, "screen_complete": complete,
            "ranks": list(RANKS), "arm_order": list(ARMS),
            "recipes": None if ladder is None else {rank: design["recipes"][rank][arm] for rank, arm in ladder.items()},
            "cells": cells}
