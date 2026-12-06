from copy import deepcopy
from pathlib import Path
import random
import sys
import unittest

from kenggo.go import Game

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kyu_parallel_moves import check_result, check_search, starting_states


class ParallelMoveTests(unittest.TestCase):
    def test_window_starts_with_both_rng_streams_and_complete_rules_history(self):
        game = Game.new(candidate_color="B")
        moves = [("B", 0), ("W", 1), ("B", 20), ("W", 21)]
        for color, action in moves[:3]:
            game = game.play(color, action)
        source = {"candidate_color": "B", "candidate_seed": 4, "other_seed": 9, "moves": moves}
        sample = {"games": {"g": source}, "cases": {"middle": {"source": "g", "start": 3, "snapshot": game.snapshot}}}
        restored, states = starting_states(sample)["middle"]
        self.assertEqual(restored.play(*moves[3]).snapshot, game.play(*moves[3]).snapshot)
        for color, seed, count in (("B", 4, 2), ("W", 9, 1)):
            rng = random.Random(seed)
            for _ in range(count):
                rng.random()
            self.assertEqual(states[color], rng.getstate())
        sample["cases"]["middle"]["snapshot"] = "wrong"
        with self.assertRaisesRegex(ValueError, "history"):
            starting_states(sample)

    def test_archived_candidate_and_serial_gpu_cover_different_raw_decisions(self):
        source = {"candidate_color": "B", "moves": [("B", 0), ("W", 1), ("B", 20), ("W", 21)]}
        sample = {"phase": "raw", "games": {"g": source}, "affinity": [0, 1],
                  "cases": {"c": {"source": "g", "start": 0, "stop": 4, "end_snapshot": "end"}}}
        job = {"id": "j", "case": "c"}
        row = {**job, "actions": [0, 7, 20, 8], "end_snapshot": "end"}
        pool = {"rows": [row], "batch_histogram": {"1": 2, "2": 1}, "worker_affinities": [[0, 1]]}
        checks = check_result(sample, pool, [job], {"j": [0, 7, 20, 8]})
        self.assertTrue(checks["ok"])
        self.assertEqual((checks["decisions"], checks["reference_choices"], checks["same_choices"]), (4, 2, 2))
        row["actions"][1] = 9
        self.assertEqual(check_result(sample, pool, [job], {"j": [0, 7, 20, 8]})["mismatches"],
                         [["j", "serial_gpu_action"]])
        row["actions"][0] = 9
        self.assertEqual(check_result(sample, pool, [job], None)["mismatches"], [["j", "archived_candidate_action"]])

    def test_search_compares_paths_visits_scores_and_actual_requests_with_singleton(self):
        trace = {"simulations": 1, "depth": 2, "policy_calls": 2, "score_queries": 1, "exact_leaves": 0,
                 "prepass_estimates": 1, "truncated_estimates": 0, "candidates": [{"action": 1, "visits": 1}],
                 "trajectories": [{"actions": [1, 2], "kind": "prepass", "tree_plies": 1, "white_score": 0.1}]}
        expected = {"reference_trace": deepcopy(trace), "reference_action": 1}
        row = {"action": 1, "trace": trace, "cache_clears": 1, "scorer_requests": ["clear", "score"]}
        trace["trajectories"][0]["white_score"] += .01
        errors, delta = check_search(expected, row)
        self.assertEqual(errors, [])
        self.assertAlmostEqual(delta, .01)
        trace["trajectories"][0].update(actions=[1, 3], white_score=.13)
        trace["candidates"][0]["visits"] += 1
        row["scorer_requests"].pop()
        self.assertCountEqual(check_search(expected, row)[0],
                              ["candidates_or_visits", "simulation_paths", "leaf_score", "scorer_requests"])
