import json
import math
import unittest

import numpy as np

from kenggo.calibration_statistics import cell_summary, choose_arm, confirmation_verdict, paired_difference


def cell(pairs, *, eligible=True):
    return dict(cell_summary(pairs, 27), eligible=eligible)


def screened(arm="greedy"):
    return {"selected": arm, "confirmation_arm": arm, "fallback": False}


class CalibrationStatisticsTests(unittest.TestCase):
    def test_missing_draw_and_explicit_unresolved_are_retained_in_color_denominators(self):
        result = cell_summary([{"B": "W", "W": "D"}, {"B": "U"}, {"B": "L", "W": "L"}], 12)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["counts"], {"W": 1, "L": 2, "D": 1, "U": 2, "missing": 1, "N": 6})
        self.assertEqual(result["score_bounds"], [1.5 / 6, 3.5 / 6])
        self.assertEqual(result["resolved_fraction"], 4 / 6)
        self.assertEqual(result["resolved_score"], 1.5 / 4)
        self.assertEqual(result["by_color"]["B"]["score_bounds"], [1 / 3, 2 / 3])
        self.assertEqual(result["by_color"]["W"]["score_bounds"], [.5 / 3, .5])
        self.assertEqual(result["by_color"]["W"]["counts"]["missing"], 1)
        self.assertEqual(result["worst_distance"], .25)
        json.dumps(result, allow_nan=False)

    def test_empty_and_unresolved_only_keep_undefined_scores_distinct(self):
        empty = cell_summary([], 2)
        pending = cell_summary([{"B": None, "W": "U"}], 2)
        self.assertIsNone(empty["score_bounds"])
        self.assertIsNone(empty["interval"])
        self.assertIsNone(empty["worst_distance"])
        self.assertEqual(pending["score_bounds"], [0., 1.])
        self.assertEqual(pending["interval"], [0., 1.])
        self.assertEqual(pending["counts"]["N"], 2)
        self.assertIsNone(pending["resolved_score"])
        self.assertIsNone(paired_difference([], [], 3)["gain_bounds"])
        with self.assertRaises(ValueError):
            cell_summary([{"B": "timeout", "W": "U"}], 2)
        with self.assertRaises(ValueError):
            cell_summary([], -1)

    def test_constant_color_pairs_use_bounded_uncertainty_even_with_different_colors(self):
        pairs = [{"B": "W", "W": "L"}] * 8
        result = cell_summary(pairs, 3)
        width = math.sqrt(math.log(40) / 16)
        self.assertEqual(result["interval_methods"], ["hoeffding", "hoeffding"])
        np.testing.assert_allclose(result["interval"], [.5 - width, .5 + width])
        self.assertTrue(result["exploratory"])
        self.assertEqual(result["by_color"]["B"]["interval"][1], 1.)
        self.assertEqual(result["by_color"]["W"]["interval"][0], 0.)

    def test_difference_resamples_paired_seed_blocks_with_opposite_unresolved_endpoints(self):
        a = [{"B": "W", "W": "D"}, {"B": "U", "W": "L"}, {"B": "L", "W": "U"},
             {"B": "W", "W": "W"}, {"B": "L", "W": "L"}]
        b = [{"B": "L", "W": "W"}, {"B": "W", "W": "D"}, {"B": "L", "W": "U"},
             {"B": "U", "W": "U"}, {"B": "L", "W": "L"}]
        # Each row is candidate lower minus control upper, then candidate upper minus control lower.
        deltas = np.array([[.25, .25], [-.75, -.25], [-.5, .5], [0., 1.], [0., 0.]])
        draws = deltas[np.random.default_rng(83).integers(5, size=(10_000, 5))].mean(axis=1)
        result = paired_difference(a, b, 83)
        np.testing.assert_allclose(result["gain_bounds"], deltas.mean(axis=0))
        np.testing.assert_allclose(result["interval"], [np.quantile(draws[:, 0], .025), np.quantile(draws[:, 1], .975)])
        with self.assertRaisesRegex(ValueError, "same scheduled"):
            paired_difference(a, b[:-1], 83)
        same = paired_difference(a[:1], a[:1], 83)
        self.assertEqual(same["interval_methods"], ["hoeffding", "hoeffding"])
        self.assertLess(same["interval"][0], 0.)

    def test_exactly_five_point_shortlist_tie_uses_agreement_then_frozen_order(self):
        neutral = [{"B": "W", "W": "L"}] * 10
        close = neutral[:9] + [{"B": "W", "W": "W"}]
        far = neutral[:8] + [{"B": "W", "W": "W"}] * 2
        arms = ["greedy", "margin", "large"]
        cells = {arm: cell(p) for arm, p in zip(arms, [neutral, close, far])}
        decision = choose_arm(cells, dict(zip(arms, [.4, .48, .9])), arms)
        self.assertEqual(decision["selected"], "margin")
        self.assertEqual(decision["shortlist"], ["greedy", "margin"])
        self.assertEqual(decision["distances"]["large"], .1)
        self.assertEqual(choose_arm(cells, dict(zip(arms, [.4, .4, .9])), arms)["selected"], "greedy")
        missing = choose_arm(cells, {"greedy": None, "margin": .7}, arms)
        self.assertEqual(missing["selected"], "greedy")
        self.assertEqual(missing["tie_break"], "frozen_cost_order_without_complete_agreement")

    def test_screening_filters_unverified_missing_excess_unresolved_and_unequal_blocks(self):
        safe = [{"B": "W", "W": "L"}] * 5
        ten_percent = safe[:4] + [{"B": "W", "W": "U"}]
        excess = safe[:4] + [{"B": "U", "W": "U"}]
        cells = {"greedy": cell(safe, eligible=False), "missing": cell(safe[:4] + [{"B": "W"}]),
                 "excess": cell(excess), "allowed": cell(ten_percent), "unchecked": cell_summary(safe, 2)}
        decision = choose_arm(cells, {}, [*cells, "no_results"])
        self.assertEqual(decision["eligible"], ["allowed"])
        self.assertEqual(decision["selected"], "allowed")
        self.assertIn("missing_games", decision["reasons"]["missing"])
        self.assertIn("over_10_percent_unresolved", decision["reasons"]["excess"])
        self.assertIn("integrity_not_verified", decision["reasons"]["unchecked"])
        self.assertEqual(decision["reasons"]["no_results"], ["no_scheduled_pairs"])
        with self.assertRaisesRegex(ValueError, "same number"):
            choose_arm({"a": cell(safe), "b": cell(safe[:3])}, {}, ["a", "b"])

    def test_unresolved_screening_compares_worst_case_distance_to_half(self):
        balanced = [{"B": "W", "W": "L"}] * 10
        wide = balanced[:8] + [{"B": "W", "W": "U"}] * 2
        choice = choose_arm({"greedy": cell(balanced), "mcts": cell(wide)},
                            {"greedy": .3, "mcts": .8}, ["greedy", "mcts"])
        self.assertEqual(choice["distances"], {"greedy": 0., "mcts": .1})
        self.assertEqual(choice["selected"], "greedy")

    def test_only_fresh_eligible_nonfallback_evidence_can_support_recommendation(self):
        neutral = [{"B": "W", "W": "L"}] * 200
        selected = screened()
        verified = cell(neutral)
        verdict = confirmation_verdict(selected, verified)
        self.assertEqual((verdict["status"], verdict["recommended"]), ("supported", "greedy"))
        self.assertEqual(confirmation_verdict(selected, cell(neutral[:7]))["status"], "inconclusive")
        self.assertEqual(confirmation_verdict(selected, cell(neutral[:20]))["status"], "inconclusive")
        self.assertEqual(confirmation_verdict(selected, cell(neutral, eligible=False))["status"], "unavailable")
        self.assertEqual(confirmation_verdict(selected, None)["status"], "unavailable")
        fallback = choose_arm({"greedy": None}, {}, ["greedy"])
        self.assertIsNone(fallback["selected"])
        self.assertEqual(fallback["confirmation_arm"], "greedy")
        self.assertEqual(confirmation_verdict(fallback, verified)["status"], "diagnostic_fallback")
        self.assertIsNone(confirmation_verdict(fallback, verified)["recommended"])
        with self.assertRaisesRegex(ValueError, "different arm"):
            confirmation_verdict(selected, dict(verified, arm="mcts"))
        with self.assertRaisesRegex(ValueError, "selected during screening"):
            confirmation_verdict(dict(selected, selected=None), verified)

    def test_fresh_interval_can_establish_direction_without_recommending_a_profile(self):
        for outcome, status in (("W", "too_strong"), ("L", "too_weak")):
            evidence = cell([{"B": outcome, "W": outcome}] * 24)
            result = confirmation_verdict(screened(), evidence)
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["recommended"])
