"""Freeze fresh opening blocks and matched two-color trials for joint calibration."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from kyu_cross_rank_runtime import create, fingerprint, read


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/e4_joint_calibration_v1.json"
PLAN = ROOT / "plan/e4_joint_calibration_v1.md"
IDENTITIES = ("source_id_sha256", "canonical_sha256", "sgf_sha256", "d4_sha256")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return sha256(data).hexdigest()


def old_inputs(config):
    release = config["old_inputs"]
    return read(ROOT / release["path"], release["sha256"])["freeze"]


def deal(rows_by_scope, previous, config):
    count = 2 + max(config["screen_pairs"]) + max(config["confirm_pairs"])
    seen = {k: {r[k] for r in previous} for k in IDENTITIES}
    streams = {scope: iter(sorted(rows, key=lambda r: digest([config["deck_domain"], r["source_id_sha256"]])))
               for scope, rows in sorted(rows_by_scope.items())}
    if len(streams) != 2 or count % 2:
        raise ValueError("Both cohorts must have equal allocation")
    result = []
    for _ in range(count // 2):
        for scope, stream in streams.items():
            for row in stream:
                if any(row[k] in seen[k] for k in IDENTITIES):
                    continue
                if row["cohort"] != scope:
                    raise ValueError("Opening belongs to another population")
                for k in IDENTITIES:
                    seen[k].add(row[k])
                result.append({"opening": len(result) + 1, **{k: row[k] for k in IDENTITIES},
                               "actions": row["actions"], "cohort": scope, "snapshot": row["snapshot"]})
                break
            else:
                raise ValueError("Insufficient distinct exposed development openings")
    return result


def prepare_deck(run):
    from kyu_selfplay_openings import SAMPLE, SCOPES, candidates
    config = read(CONFIG)
    old = old_inputs(config)["inputs"]["deck"]
    previous = read(ROOT / old["path"], old["sha256"])["openings"]
    sample = read(ROOT / SAMPLE["path"], SAMPLE["sha256"])
    populations, audit = {}, {}
    for scope in SCOPES:
        populations[scope], audit[scope] = candidates(sample, scope)
    deck = deal(populations, previous, config)
    run.mkdir(parents=True, exist_ok=True)
    create(run / "deck.json", {"schema": "kyu_joint_deck_v1", "domain": config["deck_domain"],
                              "sample": SAMPLE, "old_deck": old, "source_audit": audit,
                              "excluded_previous": len(previous), "openings": deck})
    return deck


def recipe(method, rank, config, legacy):
    if method in ("raw", "legacy", "greedy", "common3"):
        arm = {"raw": "raw", "legacy": legacy[rank], "greedy": "greedy", "common3": "three"}[method]
        return [[arm, 1000]]
    number = int(rank[:-1])
    ranks = config["ramp_ranks"]
    low, high = (0, 1) if number >= ranks[1] else (1, 2)
    span, step = ranks[low] - ranks[high], ranks[low] - number
    if not 0 <= step <= span:
        raise ValueError("Rank outside the allowed range")
    knots = config["ramp_knots"][method]
    order = config["component_order"]
    shares = [(span - step) * knots[low].get(a, 0) + step * knots[high].get(a, 0) for a in order]
    if sum(shares) != 1000 * span or min(shares) < 0:
        raise ValueError("Invalid mixture knots")
    weights = [s // span for s in shares]
    for i in sorted(range(len(order)), key=lambda i: -(shares[i] % span))[:1000-sum(weights)]:
        weights[i] += 1
    return [[a, w] for a, w in zip(order, weights) if w]


def make_slots(frozen, stage, methods, pairs, *, offset=0):
    config, deck = frozen["protocol"], frozen["openings"]
    if stage not in ("probe", "screen", "confirm") or len(methods) != len(set(methods)) or not methods:
        raise ValueError("Invalid stage or methods")
    if set(methods) - set(config["controls"] + config["candidate_order"]):
        raise ValueError("Unknown joint method")
    stage_sizes = {"probe": 2, "screen": max(config["screen_pairs"]), "confirm": max(config["confirm_pairs"])}
    if not 0 < pairs <= stage_sizes[stage] - offset or offset < 0:
        raise ValueError("Schedule exceeds the frozen deck")
    first = {"probe": 0, "screen": 2, "confirm": 2 + stage_sizes["screen"]}[stage] + offset
    slots = []
    for opening in deck[first:first+pairs]:
        wave = []
        for panel, start in (("sl", 12), ("self", 11)):
            for number in range(start, 0, -1):
                stronger = f"{number}k"
                weaker = stronger if panel == "sl" else f"{number+1}k"
                edge = stronger if panel == "sl" else f"{weaker}-{stronger}"
                for color, other in (("B", "W"), ("W", "B")):
                    ranks = {color: stronger, other: weaker}
                    seeds = {side: int(digest([config["seed_domain"], stage, panel, edge, opening["opening"],
                                              color, side, rank])[:15], 16) for side, rank in ranks.items()}
                    for method in methods:
                        arms = {color: "mixture", other: "human" if panel == "sl" else "mixture"}
                        recipes = {side: None if arms[side] == "human" else frozen["recipes"][method][rank]
                                   for side, rank in ranks.items()}
                        wave.append({"id": f"{stage}--{method}--{panel}--{edge}--o{opening['opening']:03}--{color}",
                                     "stage": stage, "panel": panel, "method": method, "edge": edge,
                                     "kind": "same_rank" if panel == "sl" else "adjacent",
                                     "stronger": stronger, "weaker": weaker, "stronger_color": color,
                                     "cohort": opening["cohort"], "opening": opening["opening"],
                                     "block_sha256": opening["d4_sha256"],
                                     "opening_sha256": digest([]) if panel == "sl" else opening["d4_sha256"],
                                     "opening_actions": [] if panel == "sl" else opening["actions"],
                                     "ranks": ranks, "seeds": seeds, "arms": arms, "recipes": recipes})
        slots.extend(sorted(wave, key=lambda s: digest([config["seed_domain"], "order", s["id"]])))
    if len(slots) != 46 * pairs * len(methods):
        raise ValueError("Incomplete balanced joint schedule")
    return slots


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, timeout=20).strip()


def source_identity():
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Production requires a clean checkout")
    return {"commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}")}


def freeze(run):
    from kyu_joint_human import human_inputs
    from kyu_joint_game import COMPONENT_DOMAIN, JOINT_EXTRA_ARMS
    from kyu_selfplay_openings import dihedral_key
    from kenggo.go import Game
    config = read(CONFIG)
    inputs = old_inputs(config)
    for ref in (config["old_results"], *inputs["inputs"].values()):
        if fingerprint(ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError(f"Prior input changed: {ref['path']}")
    deck = read(run / "deck.json", config["deck_sha256"])
    smoke = config["human_preflight"]
    read(run / smoke["path"], smoke["sha256"])
    if digest(human_inputs()) != smoke["inputs_sha256"] or COMPONENT_DOMAIN != config["component_domain"]:
        raise ValueError("Human SL preflight or mixture generator differs from the registered protocol")
    rows = deck["openings"]
    previous = read(ROOT / deck["old_deck"]["path"], inputs["inputs"]["deck"]["sha256"])["openings"]
    n = 2 + max(config["screen_pairs"]) + max(config["confirm_pairs"])
    if (len(rows) != n or deck["domain"] != config["deck_domain"]
            or [s["opening"] for s in rows] != list(range(1, n+1))
            or len(set(r["cohort"] for r in rows)) != 2
            or any(len({r["cohort"] for r in rows[i:i+2]}) != 2 for i in range(0,n,2))):
        raise ValueError("Wrong opening deck size, order or cohort balance")
    for key in IDENTITIES:
        values = {r[key] for r in rows}
        if len(values) != n or values.intersection(r[key] for r in previous):
            raise ValueError("New opening deck overlaps old games or other blocks")
    for row in rows:
        game = Game.new()
        actions = row["actions"]
        if len(actions) != 8 or any(not 0 <= action < 361 for action in actions):
            raise ValueError("Invalid dealt opening")
        for action in actions:
            game = game.play(game.position.to_play, action)
        if row["snapshot"] != game.snapshot or digest(dihedral_key(actions)) != row["d4_sha256"]:
            raise ValueError("Opening does not reproduce")
    methods = config["controls"] + config["candidate_order"]
    recipes = {m: {f"{n}k": recipe(m, f"{n}k", config, inputs["selected_rules"]) for n in range(12,0,-1)}
               for m in methods}
    if config["extra_arms"] != JOINT_EXTRA_ARMS:
        raise ValueError("Direct search budgets disagree")
    frozen = {"schema": "kyu_joint_freeze_v1", "source": source_identity(), "protocol": config,
              "config_sha256": fingerprint(CONFIG), "plan_sha256": fingerprint(PLAN),
              "old_inputs": config["old_inputs"], "old_results": config["old_results"],
              "deck_sha256": fingerprint(run / "deck.json"), "openings": rows, "recipes": recipes,
              "human_inputs": human_inputs(), "checkpoint": inputs["inputs"]["checkpoint"],
              "gpu_referee": inputs["inputs"]["profile"], "search_budgets": {**inputs["arm_budgets"], **JOINT_EXTRA_ARMS}}
    create(run / "freeze.json", frozen)
    return fingerprint(run / "freeze.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deck","freeze"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(len(prepare_deck(args.run)) if args.action == "deck" else freeze(args.run))
