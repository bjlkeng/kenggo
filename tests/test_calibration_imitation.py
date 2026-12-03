from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from kenggo.calibration_imitation import RANKS, SALT, SCOPES, _reconstruct, _summary, prepare_sample, run_rank
from kenggo.canonical_data import digest
from kenggo.checkpoints import file_hash, save_json
from kenggo.go import Game, PASS
from kenggo.learned_agent import POLICY as RAW_POLICY


def frozen_inputs(root, entries):
    refs = {}
    for scope in SCOPES:
        values = entries.get(scope, [])
        array_file = root / (scope + ".npz")
        np.savez(array_file, policy_valid=np.array([v[3] for v in values], dtype=np.bool_),
                 action=np.zeros(len(values), dtype=np.int64))
        role = scope.removesuffix("_komi13")
        metadata = [{"source_rank_mover": rank, "canonical_sha256": game, "source_url": game,
                     "ply": ply, "role": role, "row_key": digest([game, ply]), "komi_halfpoints": 13}
                    for game, rank, ply, _ in values]
        target = root / (scope + ".json")
        pin = save_json(target, {"version": "history_diagnostic_v1", "role": role, "purpose": "assessment",
                                 "fixture_only": False, "rows": metadata,
                                 "arrays": {"path": str(array_file), "sha256": file_hash(array_file)}})
        refs[scope] = {"path": str(target), "sha256": pin}
    path = root / "inputs.json"
    pin = save_json(path, {"schema": "e2_rank_diagnostic_inputs_v1", "assessment_manifests": refs,
                           "checkpoint": {"path": "model", "sha256": "a" * 64}})
    return {"path": str(path), "sha256": pin}


def grid():
    settings = {"simulations": 3, "width": 3, "depth": 1, "exploration_points": 12, "margin_points": 0}
    return {"raw": None, "greedy": dict(settings, simulations=0), "search": settings,
            "margin": dict(settings, margin_points=2)}


class CalibrationImitationTests(unittest.TestCase):
    def test_cohort_and_game_quotas_mask_and_independent_ranks(self):
        games = [f"game-{i}" for i in range(17)]
        entries = {SCOPES[0]: [(g, "8k", j, j != 5) for g in games for j in range(6)],
                   SCOPES[1]: [("shared", "8k", 0, True), ("shared", "7k", 1, True)]}
        with TemporaryDirectory() as tmp:
            ref = frozen_inputs(Path(tmp), entries)
            sample = prepare_sample(ref)
            self.assertEqual(sample, prepare_sample(ref))
        self.assertEqual(set(sample["ranks"]), set(RANKS))
        target = sample["ranks"]["8k"]
        self.assertEqual(target["cohorts"][SCOPES[0]], {"eligible_games": 17, "eligible_positions": 85,
                                                       "selected_games": 12, "selected_positions": 48})
        sorted_games = sorted(games, key=lambda g: digest([SALT, "game", "8k", SCOPES[0], g]))[:12]
        expected = []
        for g in sorted_games:
            ordered = sorted(range(5), key=lambda ply: digest([SALT, "move", digest([g, ply])]))
            expected.extend((g, ply) for ply in ordered[:4])
        self.assertEqual([(r["game"], r["ply"]) for r in target["positions"]], [*expected, ("shared", 0)])
        self.assertEqual([r["game"] for r in sample["ranks"]["7k"]["positions"]], ["shared"])
        self.assertEqual(sample["ranks"]["4k"]["positions"], [])

    def test_overlap_across_cohorts_is_rejected_even_with_distinct_rank_and_ply(self):
        entries = {SCOPES[0]: [("shared", "8k", 0, True)], SCOPES[1]: [("shared", "7k", 1, True)]}
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "overlapping"):
            prepare_sample(frozen_inputs(Path(tmp), entries))

    def test_protected_role_or_changed_label_array_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = frozen_inputs(root, {})
            (root / (SCOPES[0] + ".npz")).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "array pin"):
                prepare_sample(ref)
            spec = json.loads(Path(ref["path"]).read_text())
            frozen = spec["assessment_manifests"][SCOPES[0]]
            manifest = json.loads(Path(frozen["path"]).read_text())
            frozen["sha256"] = save_json(frozen["path"], dict(manifest, role="final"), replace=True)
            ref["sha256"] = save_json(ref["path"], spec, replace=True)
            with self.assertRaisesRegex(ValueError, "previously exposed"):
                prepare_sample(ref)

    def test_real_mover_rank_full_prefix_and_independent_labels(self):
        moves = [("B", 0), ("W", 31), ("B", 1), ("W", 32)]
        prefix = Game.new()
        for color, action in moves[:-1]:
            prefix = prefix.play(color, action)
        record = {"rules_contract": prefix.rules, "source": {"source_url": "source", "sgf_sha256": "sgf"},
                  "metadata": {"RU": "Japanese", "KM": 6.5, "SZ": 19, "BR": "2k", "WR": "11k",
                               "OT": "5x30 byo-yomi", "TM": 1200},
                  "actions": [{"color": c, "action": a} for c, a in moves]}
        row = {"rank": "11k", "ply": 3, "row_key": digest(["source", 3])}
        meta = {**record["source"], "state_sha256": prefix.snapshot, "mover": "W"}
        self.assertEqual(_reconstruct(record, [(row, meta, 32)])[row["row_key"]], (prefix, 32))
        for r, m, label in ((dict(row, rank="2k"), meta, 32), (row, dict(meta, mover="B"), 32),
                            (row, dict(meta, state_sha256="incorrect"), 32), (row, meta, 31)):
            with self.subTest(r=r, m=m, label=label), self.assertRaisesRegex(ValueError, "canonical replay"):
                _reconstruct(record, [(r, m, label)])

    def test_no_moves_keeps_missing_coverage_and_null_estimates(self):
        result = _summary([], grid(), 55)
        self.assertEqual(result["missing_cohorts"], list(SCOPES))
        self.assertEqual(result["overall"]["margin"]["agreement"], {"estimate": None, "interval": None})
        self.assertEqual(result["cohorts"][SCOPES[1]]["games"], 0)

    def test_common_positions_and_trace_reuse_match_real_decision_rules(self):
        game = Game.new()
        observed_ranks = []

        class Policy:
            def __init__(self, client, rank):
                observed_ranks.append(rank)

            def __call__(self, state):
                return [.5, .3, .2] + [0.] * (PASS - 2)

        def score(state):
            return -1. if state.moves[-1].action == 1 else 0.

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = frozen_inputs(root, {scope: [(scope, "4k", 0, True)] for scope in SCOPES})
            sample = prepare_sample(ref)
            positions = sample["ranks"]["4k"]["positions"]
            prefixes = {r["row_key"]: (game, 0) for r in positions}
            artifacts = SimpleNamespace(checkpoint_sha256="a" * 64, normalizer_sha256="norm",
                                        model_config=SimpleNamespace(target_rank_only=True))
            referee = Mock(return_value=nullcontext(None), profile_sha256="scorer")
            components = (None, {RAW_POLICY: SimpleNamespace(artifacts=artifacts)}, referee, None)
            output = root / "output"
            with (patch("kenggo.calibration_imitation._components", return_value=components),
                  patch("kenggo.calibration_imitation._prefixes", return_value=prefixes),
                  patch("kenggo.calibration_imitation.LearnedPolicy.load", return_value=Mock()),
                  patch("kenggo.calibration_imitation.RankedPolicy", Policy),
                  patch("kenggo.calibration_imitation.OneVisitScorer", return_value=score)):
                result = run_rank({}, ref, sample, "4k", grid(), 40, output)
                with self.assertRaises(FileExistsError):
                    run_rank({}, ref, sample, "4k", grid(), 40, output)
                positions.pop()
                with self.assertRaisesRegex(ValueError, "frozen human sample"):
                    run_rank({}, ref, sample, "4k", grid(), 40, root / "other")
            self.assertEqual(observed_ranks, ["4k"])
            self.assertEqual(result["overall"]["greedy"]["agreement"]["estimate"], 1)
            self.assertEqual(result["overall"]["raw"]["expected_agreement"]["estimate"], .5)
            self.assertEqual(result["overall"]["search"]["agreement"]["estimate"], 0)
            self.assertEqual(result["overall"]["margin"]["paired_difference_vs_greedy"]["interval"], [0, 0])
            self.assertEqual(result["cost"]["score_queries"], 6)
            self.assertEqual(result["cost"]["policy_calls"], 6)
            self.assertEqual(result["row_file_sha256"], file_hash(output / "rows.jsonl"))
            self.assertEqual(json.loads((output / "result.json").read_text()), result)
            for row in map(json.loads, (output / "rows.jsonl").read_text().splitlines()):
                self.assertEqual(row["arms"]["margin"]["trace_id"], row["arms"]["search"]["trace_id"])
                self.assertEqual(row["snapshot"], game.snapshot)
                self.assertNotEqual(row["search_snapshot"], game.snapshot)
                self.assertEqual(len(row["traces"]), 2)
