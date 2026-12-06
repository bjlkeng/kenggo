from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kyu_parallel_projection import choose_mode, judge_unit_costs, MOVE_MODES, project


class ParallelProjectionTests(unittest.TestCase):
    def test_concurrency_must_pay_and_match_the_originals(self):
        modes = {name: {"verified": True, "median_wall_s": s}
                 for name, s in zip(MOVE_MODES, (100, 59, 57), strict=True)}
        self.assertEqual(choose_mode(modes, MOVE_MODES), "four1")
        modes["four4"]["median_wall_s"] = 48
        self.assertEqual(choose_mode(modes, MOVE_MODES), "four4")
        modes["four4"]["verified"] = False
        modes["four1"]["median_wall_s"] = 94
        self.assertEqual(choose_mode(modes, MOVE_MODES), "serial1x1")
        modes["serial1x1"]["verified"] = False
        self.assertIsNone(choose_mode(modes, MOVE_MODES))

    def test_effective_judge_cost_reconstructs_wall_for_same_work(self):
        trial = {"wall_s": 60, "sum_pass_s": 82, "sum_game_wall_s": 120,
                 "games": [object()] * 6, "pass_count": 41}
        cost = judge_unit_costs([trial])
        self.assertEqual(cost["seconds_per_pass"], 1)
        self.assertAlmostEqual(41 + 6 * cost["other_seconds_per_game"], 60)

    def test_project_charges_only_continuation_and_both_panels(self):
        prior = {"panels": {"rank_only": {"games": 1648, "expected_plies": 308, "opening_plies": 8, "expected_passes": 8},
                            "rank_and_search": {"games": 864, "expected_plies": 308, "opening_plies": 8, "expected_passes": 8}},
                 "scenarios_length_pass_multipliers": {"central": [1, 1], "longer": [1.3, 1.75]},
                 "reserve_fraction": .2}
        result = project(prior, .05, .3, {"seconds_per_pass": 1, "other_seconds_per_game": 7})
        self.assertEqual(result["combined"]["games"], 2512)
        self.assertAlmostEqual(result["rank_only"]["hours"]["central"], (15+8+7)*1648*1.2/3600)
        self.assertAlmostEqual(result["rank_and_search"]["hours"]["longer"],
                               ((308*1.3-8)*.3 + 8*1.75 + 7)*864*1.2/3600)
