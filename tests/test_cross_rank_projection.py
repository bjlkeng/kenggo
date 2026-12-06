from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_selfplay_projection as projection


class CrossRankProjectionTest(unittest.TestCase):
    def test_count_both_colors_and_both_move_rules(self):
        stages = ("screen/raw", "confirmation")
        history = {
            "costs_per_game": {s: {"pass_exact_calls": {"mean": 2}} for s in stages},
            "games": {s: {"actions": {"mean": 300}} for s in stages},
            "selected_rules": {f"{k}k": "slow" if k % 2 else "fast" for k in range(1, 13)},
        }
        moves = {"fast": {"gpu_s": 1}, "slow": {"gpu_s": 3}}
        judges = {"games": [{"plies": 280, "pass_count": 3, "pass_seconds": 6,
                              "route_overhead_seconds": 16} for _ in range(6)]}
        result = projection.estimate(history, moves, {"6": {"seconds_per_move": 1}}, judges)
        raw = result["panels"]["rank_only"]
        search = result["panels"]["rank_and_search"]
        self.assertEqual((raw["games"], search["games"]), (1648, 864))
        self.assertEqual(len(raw["matchups"]), 16)
        self.assertEqual(raw["expected_passes"], 4)
        self.assertEqual(search["matchups"][0]["seconds_per_move"], 2)
        hours = 1648 * (292 + 4*2 + 10) * 1.2 / 3600
        self.assertAlmostEqual(raw["wall_hours"]["central"], hours)
        self.assertAlmostEqual(result["combined_wall_hours"]["central"], hours + search["wall_hours"]["central"])

    def test_batch_width_uses_actual_completed_plies(self):
        ranks = ("12k", "10k", "8k", "6k", "3k", "1k")
        rows = [{"repeat": i, "max_batch": width, "wall_seconds": 30 if width == 6 else 39,
                 "ranks": {r: {"plies": 100, "archived_choices": 50, "same_choice": 50} for r in ranks}}
                for i in range(1, 4) for width in (1, 6)]
        self.assertAlmostEqual(projection.raw_rate(rows)["6"]["seconds_per_move"], .05)
        broken = deepcopy(rows)
        broken[-1]["ranks"]["1k"]["plies"] = 99
        with self.assertRaisesRegex(ValueError, "route"):
            projection.raw_rate(broken)
