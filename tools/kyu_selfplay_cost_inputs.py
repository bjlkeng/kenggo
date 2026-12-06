"""Summarize pinned CPU game lengths and non-move costs for planning GPU self-play."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean, quantiles


ROOT = Path(__file__).resolve().parents[1]
RELEASE = {
    "path": "manifests/e4_kyu_calibration_v1.json",
    "sha256": "734530a7fa40d55efe1650dac2054dcae1c2a9b4444828a0d3061a1cf0de5c9a",
}


def read_pin(ref):
    data = (ROOT / ref["path"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"Historical file differs from its published hash: {ref['path']}")
    return json.loads(data)


def distribution(values):
    values = list(values)
    pct = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {"n": len(values), "mean": round(mean(values), 6),
            "p10": round(pct[9], 6), "median": round(pct[49], 6),
            "p90": round(pct[89], 6), "p95": round(pct[94], 6),
            "min": round(min(values), 6), "max": round(max(values), 6)}


def game_costs(game, candidate_color):
    if game["prefix_actions"] != 0 or game["fault"] or game["cost"]["gpu_seconds"] != 0:
        raise ValueError("Expected an original empty-board CPU game without a runtime fault")
    decisions = game["decisions"]
    if len(decisions) != game["actual_actions"]:
        raise ValueError("Decisions and actual move count differ")
    row = {"actions": len(decisions), "game_wall_s": game["cost"]["wall_seconds"],
           "game_cpu_s": game["cost"]["cpu_seconds"]}
    for role, color in (("candidate", candidate_color), ("opponent", "W" if candidate_color == "B" else "B")):
        moves = [d for d in decisions if d["color"] == color]
        row[role + "_moves"] = len(moves)
        row[role + "_move_wall_s"] = fsum(d["cost"]["wall_seconds"] for d in moves)
    attempts = [*game["adjudication_attempts"],
                *(a for p in game["candidate_passes"] for a in p["attempts"])]
    judge_sum = 0.
    for method in ("pass_exact", "pass_empirical", "end_exact", "end_empirical"):
        matching = [a for a in attempts if a["method"] == method]
        wall = fsum(a["worker_cost"]["wall_seconds"] for a in matching)
        row[method + "_calls"] = len(matching)
        row[method + "_wall_s"] = wall
        judge_sum += wall
    move_time = row["candidate_move_wall_s"] + row["opponent_move_wall_s"]
    row["inside_game_other_wall_s"] = row["game_wall_s"] - move_time - judge_sum
    if row["inside_game_other_wall_s"] < 0:
        raise ValueError("Historical move and judge times exceed whole-game wall time")
    return row


def summarize_group(items):
    simple = {
        "actions": distribution(x["actions"] for x in items),
        "candidate_moves": distribution(x["candidate_moves"] for x in items),
        "candidate_color": dict(Counter(x["color"] for x in items)),
        "actions_by_candidate_color": {
            c: distribution(x["actions"] for x in items if x["color"] == c) for c in ("B", "W")
        },
        "reasons": dict(Counter(x["reason"] for x in items)),
        "unresolved": sum(x["result"] == "U" for x in items),
    }
    return simple


def summarize_costs(samples):
    return {k: distribution(x[k] for x in samples) for k in samples[0]}


def collect():
    release = read_pin(RELEASE)
    groups, costs = defaultdict(list), defaultdict(list)
    sampled_pairs, waves = Counter(), {}
    for stage_ref in release["stages"]:
        stage = read_pin(stage_ref)
        phase = stage["phase"]
        waves[phase] = len(stage["waves"])
        for wave_ref in stage["waves"]:
            wave = read_pin(wave_ref)
            for job in wave["jobs"]:
                pair = read_pin(job["result"])
                rank, arm = pair["rank"], pair["arm"]
                if job["status"] != "completed" or pair["errors"] or len(pair["games"]) != 2:
                    raise ValueError("Unexpected partial pair in completed CPU calibration")
                if phase == "screen":
                    # All available raw pairs, plus a central full wave for search configurations.
                    audit = arm == "raw" or wave["wave"] == 4
                else:
                    audit = wave["wave"] in (1, 29, 57)
                original_costs = []
                for slot in pair["games"]:
                    if (not slot["verified"] or slot["native"]["actions"] != slot["actual_actions"]
                            or slot["fault"] or slot["slot"]["profile_id"] != "human-sl-" + rank):
                        raise ValueError("Cost sample is missing an original verified same-rank game")
                    compact = {k: slot[k] for k in ("candidate_moves", "color", "reason", "result")}
                    compact["actions"] = slot["actual_actions"]
                    for key in (phase, phase + "/" + arm, phase + "/" + rank + "/" + arm):
                        groups[key].append(compact)
                    if audit:
                        record = read_pin(slot["record"])
                        if record["slot"] != slot["slot"] or record["result"] != slot["result"]:
                            raise ValueError("Original game and authorized slot differ")
                        row = game_costs(record, slot["color"])
                        if row["actions"] != compact["actions"] or not isclose(
                                row["candidate_move_wall_s"], slot["decision_wall_seconds"]):
                            raise ValueError("Original cost does not reconcile to slot totals")
                        original_costs.append(row)
                if audit:
                    pair_job = read_pin(job["job"])
                    outside = (pair_job["costs"]["wall_seconds"]
                               - fsum(r["game_wall_s"] for r in original_costs))
                    if outside < 0:
                        raise ValueError("Whole-game times exceed enclosing pair job")
                    for row in original_costs:
                        # All observations stay paired. Only the pair total times the enclosing job.
                        row["pair_overhead_half_s"] = outside / 2
                        row["all_except_both_move_calls_s"] = (
                            row["game_wall_s"] + outside / 2
                            - row["candidate_move_wall_s"] - row["opponent_move_wall_s"])
                        row["overhead_except_empirical_s"] = (
                            row["all_except_both_move_calls_s"]
                            - row["pass_empirical_wall_s"] - row["end_empirical_wall_s"])
                        for key in (phase, phase + "/" + arm, phase + "/" + rank + "/" + arm):
                            costs[key].append(row)
                    sampled_pairs[phase] += 1
    if waves != {"screen": 7, "confirmation": 57} or len(groups["screen"]) + len(groups["confirmation"]) != 3216:
        raise ValueError("Unexpected source release or missing CPU games")
    return {
        "schema": "kyu_selfplay_historical_cost_inputs_v1", "release": RELEASE,
        "stage_receipts": release["stages"], "selected_rules": release["selected"],
        "description": "Verified same-rank KengGo versus Human SL on CPU. Self-play duration is unknown.",
        "compact_sample": "All admitted verified games, including unresolved endings.",
        "cost_sample": "All seven screen waves for raw, wave four for every other screen rule, and confirmation waves 1, 29, 57. Both original colors of every sampled pair.",
        "games": {k: summarize_group(v) for k, v in sorted(groups.items())},
        "cost_sample_pairs": dict(sampled_pairs),
        "costs_per_game": {k: summarize_costs(v) for k, v in sorted(costs.items())},
        "units": "Seconds of wall time per game, except fields ending in cpu_s, counts, and moves.",
        "scopes": [
            "The move timer includes the CPU match runner's worker request and response. Candidate and opponent timers are disjoint.",
            "Each judgment worker timer includes process startup and closure, engine calls and other work in that attempt. Unresolved attempts retain their full cost.",
            "Only the designated candidate's passes received behavioral audits. Full-game judging applies to both colors.",
            "Inside-game other time includes agent initialization, board updates, meter and shutdown. Half the time outside both games in a pair covers shared job setup, pinned verification, native replay and file writing; these operations lack individual timers.",
            "Concurrent pair wall times overlap. Single-worker time per game and GPU throughput under concurrency must be estimated separately.",
            "Percentiles interpolate between observations and describe variation among the source games. They are not a confidence interval or a bound on GPU self-play.",
        ],
    }


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("output", type=Path)
    args = cmd.parse_args()
    result = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as dest:
        json.dump(result, dest, separators=(",", ":"), sort_keys=True, allow_nan=False)
        dest.write("\n")


if __name__ == "__main__":
    main()
