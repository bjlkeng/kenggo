"""Select measured execution modes and price the two frozen self-play schedules."""

from statistics import median


MOVE_MODES = ("serial1x1", "four1", "four4")
JUDGE_MODES = ("one", "four")


def choose_mode(modes, order):
    """Prefer simpler modes within 5% of the fastest eligible median wall time."""
    serial = order[0]
    if not modes[serial]["verified"]:
        return None
    threshold = modes[serial]["median_wall_s"] / 1.10
    eligible = [mode for mode in order[1:] if modes[mode]["verified"]
                and modes[mode]["median_wall_s"] <= threshold]
    if not eligible:
        return serial
    best = min(modes[mode]["median_wall_s"] for mode in eligible)
    return next(mode for mode in eligible if modes[mode]["median_wall_s"] <= 1.05 * best)


def judge_unit_costs(rounds):
    """Allocate observed makespan between passes and the rest of the six routes."""
    passes, remaining = [], []
    for row in rounds:
        summed = row["sum_game_wall_s"]
        if (len(row["games"]) != 6 or row["pass_count"] != 41 or
                not 0 < row["sum_pass_s"] < summed or not row["wall_s"] > 0):
            raise ValueError("Expected six complete timed routes with 41 passes")
        scale = row["wall_s"] / summed
        passes.append(scale * row["sum_pass_s"] / row["pass_count"])
        remaining.append(scale * (summed - row["sum_pass_s"]) / len(row["games"]))
    return {"seconds_per_pass": median(passes), "other_seconds_per_game": median(remaining)}


def project(previous, raw_s, search_s, judge):
    stages = previous["panels"]
    result = {}
    for phase, seconds in (("rank_only", raw_s), ("rank_and_search", search_s)):
        model = stages[phase]
        hours = {}
        for case, (length, pass_count) in previous["scenarios_length_pass_multipliers"].items():
            plies = length * model["expected_plies"] - model["opening_plies"]
            passes = pass_count * model["expected_passes"]
            game_s = plies * seconds + passes * judge["seconds_per_pass"] + judge["other_seconds_per_game"]
            hours[case] = model["games"] * game_s * (1 + previous["reserve_fraction"]) / 3600
        result[phase] = {"games": model["games"], "move_s": seconds, "hours": hours}
    result["combined"] = {"games": sum(item["games"] for item in result.values()),
                          "hours": {case: sum(item["hours"][case] for item in result.values())
                                    for case in previous["scenarios_length_pass_multipliers"]}}
    return result
