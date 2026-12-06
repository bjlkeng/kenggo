"""Summarize the frozen CPU/GPU move comparison from saved records."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PIN = "3b989870a5a3ccfe05623362649cf17569eb11fb331fd8bb729108babd3df821"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path):
    return {"path": path.resolve().relative_to(ROOT).as_posix(), "sha256": sha(path)}


def describe(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(ordered), "mean": mean(ordered), "median": median(ordered),
            "min": ordered[0], "max": ordered[-1], "p95_nearest_rank": ordered[math.ceil(.95 * len(ordered)) - 1]}


def verified_records(sample):
    unique = {row["record"]["sha256"]: row for row in sample["rows"]}
    for pin, row in unique.items():
        record_path = ROOT / row["record"]["path"]
        record = json.loads(record_path.read_text())
        receipt_path = record_path.parents[1] / "slots" / record_path.name
        receipt = json.loads(receipt_path.read_text())
        if (sha(record_path) != pin or sha(receipt_path) != row["slot_sha256"]
                or sha(record_path.with_suffix(".sgf")) != record["sgf_sha256"]
                or receipt["record"]["sha256"] != pin or not receipt["verified"]
                or receipt["native"]["snapshot"] != record["snapshot"]):
            raise ValueError(f"Source or native verification changed: {record_path}")
    return len(unique)


def mapped_leaves(trace):
    leaves = {}
    for row in trace["trajectories"]:
        key = (tuple(row["actions"]), row["kind"])
        if key in leaves and leaves[key] != row["white_score"]:
            raise ValueError("Repeated search path has contradictory stored lead")
        leaves[key] = row["white_score"]
    return leaves


def compare_position(entry, passes):
    first = passes[0]
    times = [p["gpu_wall"] for p in passes]
    result = {"snapshot": entry["snapshot"], "arm": entry["arm"], "rank": entry["rank"], "color": entry["color"],
              "record_sha256": entry["record"]["sha256"], "ply": entry["move_index"],
              "cpu_action": first["cpu_action"], "cpu_wall_seconds": first["cpu_wall"],
              "gpu_action_by_pass": [p.get("gpu_action") for p in passes],
              "gpu_wall_seconds_by_pass": times, "gpu_mean_wall_seconds": mean(times),
              "gpu_median_wall_seconds": median(times), "errors": [p["error"] for p in passes if "error" in p],
              "cpu_policy_calls": first["cpu_calls"], "gpu_policy_calls": first.get("gpu_calls"),
              "cpu_score_queries": first.get("cpu_queries", 0), "gpu_score_queries": first.get("gpu_queries", 0)}
    if first.get("cpu_search") is None or "error" in first:
        return result
    old, new = first["cpu_search"], first["gpu_search"]
    old_priors = {c["action"]: c["prior"] for c in old["candidates"]}
    new_priors = {c["action"]: c["prior"] for c in new["candidates"]}
    result["changed_root_top_prior_action"] = old["candidates"][0]["action"] != new["candidates"][0]["action"]
    result["changed_shortlist"] = old_priors.keys() != new_priors.keys()
    result["common_root_prior_absolute_deltas"] = [abs(old_priors[a] - new_priors[a])
                                                    for a in sorted(old_priors.keys() & new_priors.keys())]
    original, gpu = mapped_leaves(old), mapped_leaves(new)
    result["original_distinct_leaf_count"] = len(original)
    result["gpu_only_leaf_count"] = len(gpu.keys() - original.keys())
    result["shared_leaf_deltas"] = [{"path": k[0], "kind": k[1], "cpu_white_points": original[k],
                                    "gpu_white_points": gpu[k], "gpu_minus_cpu_points": gpu[k] - original[k]}
                                   for k in sorted(original.keys() & gpu.keys())]
    return result


def arm_summary(positions, phase, arm):
    cpu = [p["cpu_wall_seconds"] for p in positions]
    gpu = [p["gpu_mean_wall_seconds"] for p in positions]
    priors = [v for p in positions for v in p.get("common_root_prior_absolute_deltas", ())]
    deltas = [v["gpu_minus_cpu_points"] for p in positions for v in p.get("shared_leaf_deltas", ())]
    rounds = len(positions[0]["gpu_action_by_pass"])
    round_means = [mean(p["gpu_wall_seconds_by_pass"][rep] for p in positions) for rep in range(rounds)]
    comparable = phase == "full" or arm in ("raw", "greedy")
    return {"positions": len(positions), "cpu_archive_move_seconds": describe(cpu),
            "gpu_per_position_mean_seconds": describe(gpu), "cpu_archive_mean_move_seconds": mean(cpu),
            "gpu_mean_move_seconds": mean(gpu), "gpu_round_mean_seconds": round_means,
            "gpu_mean_decisions_per_second": 1 / mean(gpu),
            "archived_to_gpu_wall_ratio": mean(cpu) / mean(gpu) if comparable else None,
            "cpu_archive_mean_decisions_per_second": 1 / mean(cpu),
            "errors_all_passes": sum(len(p["errors"]) for p in positions),
            "same_selected_action": sum(p["gpu_action_by_pass"][0] == p["cpu_action"] for p in positions),
            "changed_gpu_action_across_passes": sum(len(set(p["gpu_action_by_pass"])) > 1 for p in positions),
            "same_policy_calls": sum(p["gpu_policy_calls"] == p["cpu_policy_calls"] for p in positions),
            "same_score_queries": sum(p["gpu_score_queries"] == p["cpu_score_queries"] and not p["errors"]
                                      for p in positions),
            "changed_shortlists": sum(p.get("changed_shortlist", False) for p in positions),
            "changed_root_top_prior_actions": sum(p.get("changed_root_top_prior_action", False) for p in positions),
            "absolute_root_prior_differences": describe(priors),
            "original_distinct_leaves_by_position": sum(p.get("original_distinct_leaf_count", 0) for p in positions),
            "gpu_only_leaves": sum(p.get("gpu_only_leaf_count", 0) for p in positions),
            "same_path_and_kind_leaves": len(deltas), "signed_white_lead_differences_on_shared_leaves": describe(deltas),
            "abs_score_delta_points_on_shared_leaves": describe([abs(v) for v in deltas])}


def summarize(round_files, sample, phase):
    data = [json.loads(path.read_text()) for path in round_files]
    expected = {row["snapshot"]: row for row in sample["rows"]}
    grouped = defaultdict(list)
    for rep, d in enumerate(data, 1):
        if (d["round"] != rep or d["phase"] != phase or d["sample_sha256"] != SAMPLE_PIN
                or {r["snapshot"] for r in d["rows"]} != expected.keys() or len(d["rows"]) != len(expected)):
            raise ValueError("Incomplete, duplicate or incorrectly identified round")
        for r in d["rows"]:
            if not math.isfinite(r["gpu_wall"]) or r["gpu_wall"] <= 0 or r["cpu_wall"] <= 0:
                raise ValueError("Invalid latency")
            grouped[r["snapshot"]].append(r)
    positions = [compare_position(row, grouped[key]) for key, row in expected.items()]
    by_arm = {"all": arm_summary(positions, phase, "all")}
    for arm in sorted({r["arm"] for r in positions}):
        by_arm[arm] = arm_summary([r for r in positions if r["arm"] == arm], phase, arm)
    return {"jobs": [reference(q) for q in round_files], "passes": len(data), "by_arm": by_arm,
            "seconds": {"cpu": sum(r["resources"]["cpu_seconds"] for r in data),
                        "gpu_reserved_upper_bound": sum(r["gpu_seconds_upper_bound"] for r in data),
                        "initializations": [r.get("initialization_seconds") for r in data]}}, positions


def compare_scorers(live, replayed):
    cached = {p["snapshot"]: p for p in replayed}
    conditions = sorted({p["arm"] for p in live})
    comparisons = {}
    for arm in ["all", *conditions]:
        group = [p for p in live if arm == "all" or p["arm"] == arm]
        differences = []
        comparable = 0
        for p in group:
            other = cached[p["snapshot"]]
            if p["errors"] or other["errors"]:
                continue
            comparable += 1
            if p["gpu_action_by_pass"][0] != other["gpu_action_by_pass"][0]:
                differences.append({"snapshot": p["snapshot"], "rank": p["rank"], "arm": p["arm"], "ply": p["ply"],
                                    "live": p["gpu_action_by_pass"][0], "cached": other["gpu_action_by_pass"][0]})
        comparisons[arm] = {"positions": len(group), "comparable": comparable,
                            "same_action": comparable - len(differences), "differences": differences}
    return comparisons


def save(path, data):
    with path.open("x") as dest:
        json.dump(data, dest, sort_keys=True, indent=2, allow_nan=False)
        dest.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", required=True)
    parser.add_argument("--archived", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--detail", required=True, type=Path)
    args = parser.parse_args()
    sample_file = args.directory / "sample.json"
    if sha(sample_file) != SAMPLE_PIN:
        raise ValueError("Original sample pin changed")
    sample = json.loads(sample_file.read_text())
    source_count = verified_records(sample)
    if len(sample["rows"]) != 99 or len({r["snapshot"] for r in sample["rows"]}) != 99 or source_count != 33:
        raise ValueError("Expected 99 distinct frozen prefixes from 33 native-verified games")
    result = {"sample": reference(sample_file), "verified_source_records": source_count,
              "cpu_summary_sha256": sample["summary_sha256"], "generator": reference(Path(__file__)),
              "scope": "Complete single-worker round-trip per matched position. Prior CPU jobs shared three "
                       "physical cores among six workers. The GPU job uses one active match agent. Hardware "
                       "and background load both differ. Archived-leaves uses stored values and omits live CPU "
                       "scorer cost. Each GPU pass starts a fresh worker and scorer. Move latency excludes startup, "
                       "judgment and replay. Each unique prefix contributes one mean over passes. Decisions and "
                       "numerical differences use the first pass; distinct leaf paths count once per prefix.",
              "cost_scope": "Per-round parent and sampled/reaped child CPU, and GPU reserved wall from worker "
                            "spawn through teardown. Lock wait and one-time sample reconstruction are outside these totals."}
    detail = {}
    for label, phase in [(args.full, "full"), (args.archived, "archived-leaves")]:
        files = sorted((args.directory / label).glob("round-*.json"))
        if len(files) != (sample["rounds"] if phase == "full" else 1):
            raise ValueError(f"Missing or unexpected rounds for {phase}")
        result[phase], detail[phase] = summarize(files, sample, phase)
    result["live_scorer_vs_archived_scorer"] = compare_scorers(detail["full"], detail["archived-leaves"])
    if args.output.exists() or args.detail.exists() or args.output.resolve() == args.detail.resolve():
        raise ValueError("Supply two different, unused output paths")
    save(args.detail, detail)
    result["paired_prefixes"] = reference(args.detail)
    save(args.output, result)


if __name__ == "__main__":
    main()
