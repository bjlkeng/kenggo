from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kenggo.canonical_data import digest
from kenggo.checkpoints import save_json
from kenggo.go import Game
from kenggo.rollout_imitation import (SALT, SCOPES, _prefixes, _replay_selected, prepare_positions,
                                     run_imitation, summarize_imitation)
from kenggo.rollout_search import SearchBudget


def frozen(directory, rows):
    path = Path(directory) / "frozen.json"
    pin = save_json(path, {"schema": "e2_rank_diagnostic_inputs_v1", "dev": rows,
                           "assessment_manifests": dict.fromkeys(SCOPES), "checkpoint": {"sha256": "a" * 64}})
    return {"path": str(path), "sha256": pin}


def position(scope, game, ply):
    return {"scope": scope, "game": game, "ply": ply, "row_key": digest([game, ply]), "rank": "12k", "row": ply}


def measured(scope, game, ply, greedy, searched):
    def decision(action):
        return {"action": action, "chosen_prior": .25, "policy_calls": 1, "score_queries": 0, "wall_seconds": .1}
    return {**position(scope, game, ply), "human_action": 0, "human_probability": .25,
            "arms": {"raw": decision(1), "greedy": decision(greedy), "mcts3": decision(searched)}}


class RolloutImitationTests(unittest.TestCase):
    def test_hash_quota_and_cohort_guard_before_targets_are_opened(self):
        rows = [position(SCOPES[0], "A", i) for i in range(10)]
        rows += [position(SCOPES[1], "B", 7), {**position(SCOPES[0], "C", 2), "rank": "6k"}]
        expected = sorted(rows[:10], key=lambda r: sha256((SALT + r["row_key"]).encode()).digest())[:4] + [rows[10]]
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(prepare_positions(frozen(tmp, list(reversed(rows)))), expected)
        bad = [*rows, position(SCOPES[1], "A", 20)]
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "shared across cohorts"):
            prepare_positions(frozen(tmp, bad))

    def test_canonical_prefix_is_independent_of_the_label_and_keeps_full_history(self):
        game = Game.new()
        moves = [("B", 0), ("W", 32), ("B", 1), ("W", 33), ("B", 2)]
        for color, action in moves[:-1]:
            game = game.play(color, action)
        record = {"rules_contract": game.rules, "source": {"source_url": "game", "sgf_sha256": "x"},
                  "metadata": {"RU": "Japanese", "KM": 6.5, "SZ": 19, "BR": "12k", "WR": "8k",
                               "OT": "5x30 byo-yomi", "TM": 1200},
                  "actions": [{"color": c, "action": a} for c, a in moves]}
        selected = position(SCOPES[0], "game", 4)
        metadata = {"state_sha256": game.snapshot, "mover": "B", **record["source"]}
        result = _replay_selected(record, [(selected, metadata, 2)])
        prefix, target = result[selected["row_key"]]
        self.assertEqual(prefix, game)
        self.assertEqual(target, 2)
        for changed, label in ((metadata, 3), ({**metadata, "state_sha256": "elsewhere"}, 2),
                               ({**metadata, "mover": "W"}, 2)):
            with self.assertRaisesRegex(ValueError, "recorded line"):
                _replay_selected(record, [(selected, changed, label)])

    def test_protected_role_is_rejected_before_reading_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            pin = save_json(path, {"version": "history_diagnostic_v1", "role": "final"})
            spec = {"assessment_manifests": {SCOPES[0]: {"path": str(path), "sha256": pin}}}
            with self.assertRaisesRegex(ValueError, "original development assessment"):
                _prefixes(spec, [], "x")

    def test_game_weighting_paired_bootstrap_and_raw_expectation(self):
        rows = [measured(SCOPES[0], "A", i, 1, 0) for i in range(4)]
        rows += [measured(SCOPES[0], "B", 0, 0, 1), measured(SCOPES[1], "C", 0, 0, 0)]
        result = summarize_imitation(rows, seed=5)
        self.assertEqual((result["positions"], result["games"]), (6, 3))
        self.assertEqual(result["overall"]["mcts3"]["agreement"]["estimate"], .75)
        self.assertEqual(result["cohorts"][SCOPES[0]]["arms"]["mcts3"]["agreement"]["estimate"], .5)
        self.assertEqual(result["overall"]["mcts3"]["paired_difference_vs_greedy"],
                         {"estimate": 0., "interval": [-.5, .5]})
        self.assertEqual(result["overall"]["raw"]["agreement"]["estimate"], 0)
        self.assertEqual(result["overall"]["raw"]["expected_agreement"]["estimate"], .25)
        self.assertEqual(result["overall"]["raw"]["expected_difference_vs_greedy"]["estimate"], -.5)
        self.assertAlmostEqual(result["overall"]["raw"]["nll"]["estimate"], -math.log(.25))
        self.assertNotIn("nll", result["overall"]["mcts3"])
        self.assertEqual(result, summarize_imitation(rows, seed=5))
        rows[0]["human_probability"] = 0
        no_mass = summarize_imitation(rows, seed=5)["overall"]
        self.assertIsNone(no_mass["raw"]["nll"]["estimate"])
        self.assertEqual(no_mass["mcts3"], result["overall"]["mcts3"])

    def test_frozen_run_uses_same_prefix_and_retains_costs_and_both_raw_measures(self):
        game = Game.new()
        rows = [position(SCOPES[0], "a", 0), position(SCOPES[1], "b", 0)]
        prefixes = {r["row_key"]: (game, 0) for r in rows}
        observed = []

        class FixedPolicy:
            def __init__(self, client, rank):
                self.rank = rank

            def __call__(self, state):
                observed.append(state)
                legal = state.legal_mask()
                first = [i for i, v in enumerate(legal) if v][:3]
                values = [0.] * len(legal)
                for index, weight in zip(first, (.5, .3, .2)):
                    values[index] = weight
                return values

        artifacts = SimpleNamespace(checkpoint_sha256="a" * 64, normalizer_sha256="x",
                                    model_config=SimpleNamespace(target_rank_only=True))
        configs = {"greedy": SearchBudget(0), "mcts3": SearchBudget(3, depth=2)}
        with tempfile.TemporaryDirectory() as tmp:
            ref = frozen(tmp, rows)
            output = Path(tmp) / "measure"
            with (patch("kenggo.rollout_imitation._prefixes", return_value=prefixes),
                  patch("kenggo.rollout_imitation.LearnedPolicy.load", return_value=Mock()),
                  patch("kenggo.rollout_search.RankedPolicy", FixedPolicy),
                  patch("kenggo.rollout_search.OneVisitScorer", return_value=lambda g: 0.)):
                result = run_imitation(ref, rows, artifacts, nullcontext, configs, 11, output)
                with self.assertRaises(FileExistsError):
                    run_imitation(ref, rows, artifacts, nullcontext, configs, 11, output)
            measured_rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
            self.assertEqual(result["overall"]["raw"]["expected_agreement"]["estimate"], .5)
            self.assertEqual(result["totals"]["raw"]["policy_calls"], 2)
            self.assertGreaterEqual(result["totals"]["mcts3"]["score_queries"], 2)
            self.assertEqual(result["overall"]["greedy"]["agreement"]["estimate"], 1.)
            self.assertEqual(result, json.loads((output / "summary.json").read_text()))
        self.assertTrue(all(r["snapshot"] == game.snapshot for r in measured_rows))
        self.assertTrue(all(r["search_snapshot"] == replace(game, candidate_color="B").snapshot for r in measured_rows))
        self.assertTrue(all(state.candidate_color == "B" for state in observed))
        self.assertFalse(game.moves)


if __name__ == "__main__":
    unittest.main()
