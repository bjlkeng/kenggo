"""Estimate the proposed two-player schedule from archived CPU decisions and measured GPU work."""

from collections import defaultdict
import math
from statistics import mean, median


NEIGHBORS = [(f"{weak}k", f"{weak-1}k") for weak in range(12, 1, -1)]
ANCHORS = [("12k", "9k"), ("9k", "6k"), ("6k", "3k"), ("3k", "1k"), ("12k", "1k")]
PANELS = {"rank_only": (64, 24), "rank_and_search": (32, 16)}
OPENING_PLIES = 8


def move_latencies(sample, rounds):
    """Compare one saved CPU observation per prefix with its median warm GPU latency."""
    frozen = {r["snapshot"]: (r["rank"], r["arm"]) for r in sample["rows"]}
    if len(frozen) != 99 or len(rounds) != 5:
        raise ValueError("Expected all 99 prespecified prefixes and five GPU repetitions")
    observations = defaultdict(list)
    for batch in rounds:
        rows = batch["rows"]
        if (batch["phase"] != "full" or len(rows) != len(frozen)
                or {r["snapshot"] for r in rows} != set(frozen)):
            raise ValueError("Incomplete full GPU repetition")
        for row in rows:
            if ((row["rank"], row["arm"]) != frozen[row["snapshot"]] or "error" in row
                    or not all(math.isfinite(row[k]) and row[k] > 0 for k in ("cpu_wall", "gpu_wall"))):
                raise ValueError("Invalid move timing or identity")
            observations[row["snapshot"]].append(row)
    by_arm = defaultdict(list)
    for group in observations.values():
        first = group[0]
        if any(r["cpu_action"] != first["cpu_action"] or r["cpu_wall"] != first["cpu_wall"] for r in group):
            raise ValueError("Repeated GPU measurements name different CPU decisions")
        by_arm[first["arm"]].append((first["cpu_wall"], median(r["gpu_wall"] for r in group),
                                     all(r["gpu_action"] == first["cpu_action"] for r in group)))
    return {arm: {"positions": len(timings), "cpu_s": mean(x[0] for x in timings),
                  "gpu_s": mean(x[1] for x in timings), "same_every_repeat": sum(x[2] for x in timings)}
            for arm, timings in by_arm.items()}


def raw_rate(repeats):
    widths = defaultdict(list)
    identities = set()
    frozen = None
    for repeat in repeats:
        key = (repeat["repeat"], repeat["max_batch"])
        if key in identities or key[0] not in range(1, 6) or key[1] not in (1, 6):
            raise ValueError("Unexpected raw route repetition")
        identities.add(key)
        counts = repeat["ranks"]
        sizes = {rank: (v["plies"], v["archived_choices"]) for rank, v in counts.items()}
        if (set(sizes) != {"12k", "10k", "8k", "6k", "3k", "1k"} or frozen is not None and sizes != frozen
                or any(not 0 <= counts[k]["same_choice"] <= checked <= n or checked == 0
                       for k, (n, checked) in sizes.items()) or not math.isfinite(repeat["wall_seconds"])
                or repeat["wall_seconds"] <= 0):
            raise ValueError("Incomplete archived policy route or invalid timer")
        frozen = sizes
        plies = sum(n for n, _ in sizes.values())
        widths[key[1]].append(repeat["wall_seconds"] / plies)
    if set(widths) != {1, 6} or min(map(len, widths.values())) < 3:
        raise ValueError("Need multiple observed full raw routes at both batch sizes")
    return {str(k): {"n": len(v), "seconds_per_move": median(v), "min_s": min(v), "max_s": max(v)}
            for k, v in widths.items()}


def estimate(history, moves, raw, judging):
    games = judging["games"]
    if len(games) != 6 or any(r["plies"] <= 0 or r["pass_count"] < 2 for r in games):
        raise ValueError("Missing complete archived GPU game routes")
    pass_seconds = sum(r["pass_seconds"] for r in games) / sum(r["pass_count"] for r in games)
    ending = mean(r["route_overhead_seconds"] - r["pass_seconds"] for r in games)
    scenarios = {"shorter": (.8, .65), "central": (1., 1.), "longer": (1.3, 1.75)}
    projections = {}
    for name, (adjacent_pairs, anchor_pairs) in PANELS.items():
        raw_panel = name == "rank_only"
        stage = "screen/raw" if raw_panel else "confirmation"
        budget = history["costs_per_game"][stage]
        plies = history["games"][stage]["actions"]["mean"]
        # Both future players receive a pass audit. Historical games audited one designated side.
        passes = 2 * budget["pass_exact_calls"]["mean"]
        matchup_times = []
        for edges, pairs in ((NEIGHBORS, adjacent_pairs), (ANCHORS, anchor_pairs)):
            for weaker, stronger in edges:
                if raw_panel:
                    sec_per_move = raw["6"]["seconds_per_move"]
                else:
                    sec_per_move = mean(moves[history["selected_rules"][rank]]["gpu_s"] for rank in (weaker, stronger))
                matchup_times.append({"weaker": weaker, "stronger": stronger, "games": 2 * pairs,
                                      "seconds_per_move": sec_per_move})
        count = sum(e["games"] for e in matchup_times)
        estimate_hours = {}
        for scenario, (length_scale, pass_scale) in scenarios.items():
            seconds = sum(e["games"] * ((plies * length_scale - OPENING_PLIES) * e["seconds_per_move"]
                          + passes * pass_scale * pass_seconds + ending) for e in matchup_times)
            estimate_hours[scenario] = seconds * 1.20 / 3600
        projections[name] = {"games": count, "expected_plies": plies, "opening_plies": OPENING_PLIES,
                             "expected_passes": passes,
                             "wall_hours": estimate_hours, "matchups": matchup_times}
    return {"scenarios_length_pass_multipliers": scenarios, "reserve_fraction": .20,
            "gpu_seconds_per_audited_pass": pass_seconds, "other_route_seconds_per_game": ending,
            "panels": projections,
            "combined_wall_hours": {case: sum(p["wall_hours"][case] for p in projections.values())
                                    for case in scenarios}}
