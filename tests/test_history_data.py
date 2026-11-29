"""Small replay parity and immutable-sample checks for history sidecars."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from kenggo import continuation_data as base_data
from kenggo import history_data as data
from kenggo.canonical_data import digest
from kenggo.checkpoints import save_json
from kenggo.encoding import encode
from kenggo.examples import ExampleConfig
from kenggo.go import Game, PASS
from encoding_fixtures import record
from test_continuation_data import refs
from test_recorded_data import bundle


def rows_for(source, count, *, role="train"):
    return [{"source_url": source, "canonical_sha256": digest([source, "canonical"]),
             "sgf_sha256": digest([source, "sgf"]), "role": role, "ply": ply,
             "mover": "B" if ply % 2 == 0 else "W", "row_key": digest([source, ply])}
            for ply in range(count)]


class HistoryArrayTests(unittest.TestCase):
    def test_pre_move_parity_includes_pass_and_captured_stones(self):
        actions = np.asarray([1, 0, 19, 200, PASS, 201, 2, 202], dtype=np.int16)
        rows = rows_for("capture", len(actions))
        histories = data.history_arrays(rows, actions, expected_counts={"capture": len(actions)})
        game = Game.new()
        for index, action in enumerate(actions):
            expected = encode(game, history=64)
            for name in data.HISTORY_FIELDS:
                np.testing.assert_array_equal(histories[name][index], expected[name])
            if index == 3:
                self.assertFalse(expected["board"][:2, 0, 0].any())
                self.assertIn(0, histories["history_actions"][index])
            game = game.play(game.position.to_play, int(action))
        self.assertEqual(histories["history_actions"][5, -1], PASS)
        self.assertTrue(histories["history_valid"][5, -1])
        self.assertEqual(histories["history_colors"][5, -1], -1)
        self.assertFalse(histories["history_valid"][0].any())
        self.assertTrue((histories["history_actions"][0] == -1).all())
        self.assertTrue(all(not array.flags.writeable for array in histories.values()))

    def test_current_and_future_targets_do_not_enter_history(self):
        rows = rows_for("game", 9)
        actions = np.arange(9, dtype=np.int16)
        original = data.history_arrays(rows, actions)
        changed = actions.copy()
        changed[4:] = np.arange(100, 105)
        result = data.history_arrays(rows, changed)
        for name in data.HISTORY_FIELDS:
            np.testing.assert_array_equal(original[name][:5], result[name][:5])
        self.assertEqual(original["history_actions"][5, -1], 4)
        self.assertEqual(result["history_actions"][5, -1], 100)

    def test_window_boundaries_keep_the_most_recent_prior_moves(self):
        rows = rows_for("long", 70)
        actions = np.arange(70, dtype=np.int16)
        histories = data.history_arrays(rows, actions)
        for ply in (0, 1, 8, 32, 64, 69):
            for width in (0, 8, 32, 64):
                selected = histories["history_actions"][ply, 64 - width:]
                expected = [-1] * max(width - ply, 0) + list(range(max(0, ply - width), ply))
                self.assertEqual(selected.tolist(), expected)

    def test_shard_boundaries_and_interleaved_games_do_not_change_histories(self):
        rows = rows_for("one", 5) + rows_for("two", 3)
        actions = np.asarray([0, 1, PASS, 3, 4, 100, 101, 102], dtype=np.int16)
        expected = data.history_arrays(rows, actions, expected_counts={"one": 5, "two": 3})
        order = np.asarray([7, 0, 5, 2, 6, 4, 1, 3])
        shards = [order[:2], order[2:5], order[5:]]
        joined_rows = [rows[index] for shard in shards for index in shard]
        joined_actions = np.concatenate([actions[shard] for shard in shards])
        result = data.history_arrays(joined_rows, joined_actions, expected_counts={"one": 5, "two": 3})
        for name in data.HISTORY_FIELDS:
            np.testing.assert_array_equal(result[name], expected[name][order])

    def test_gaps_duplicates_truncated_games_wrong_colors_and_identity_fail(self):
        rows = rows_for("game", 4)
        actions = np.arange(4, dtype=np.int16)
        cases = [(rows[1:], actions[1:]), (rows[:2] + rows[3:], actions[[0, 1, 3]]),
                 (rows + rows[-1:], np.append(actions, actions[-1])), (rows[:-1], actions[:-1])]
        for invalid, labels in cases:
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                data.history_arrays(invalid, labels, expected_counts={"game": 4})
        for change in ({"mover": "B"}, {"row_key": digest("wrong")},
                       {"canonical_sha256": digest("wrong")}, {"role": "final"}):
            invalid = deepcopy(rows)
            invalid[1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                data.history_arrays(invalid, actions)

    def test_budget_interrupts_preparation(self):
        with self.assertRaisesRegex(RuntimeError, "deadline"):
            data.history_arrays(rows_for("game", 2), np.asarray([0, 1], dtype=np.int16),
                                check_budget=mock.Mock(side_effect=RuntimeError("deadline")))


class HistoryDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        records = [record("fit", moves=";B[ba];W[aa];B[ab];W[kk];B[];W[ll]"),
                   record("second", moves=";B[pp];W[qq]"),
                   record("development", day="2025-09-04", groups=("held", "alice"),
                          moves=";B[cc];W[dd];B[];W[ee]")]
        self.common = bundle(self.root / "data", records, config=ExampleConfig(shard_size=2))
        self.inputs = refs(self.common)
        train, development = records[0]["source"]["source_url"], records[-1]["source"]["source_url"]
        monitor = base_data.prepare_diagnostic(self.inputs, self.root / "monitor", purpose="train_monitor",
            role="train", source_ids=[train], aggregate_ranks=["5k", "1d"])
        stopping = base_data.prepare_diagnostic(self.inputs, self.root / "stopping", purpose="epoch_validation",
            role="validation_development", source_ids=[development], aggregate_ranks=["5k", "1d"])
        assessment = base_data.prepare_diagnostic(self.inputs, self.root / "assessment", purpose="assessment",
            role="validation_development", source_ids=[development], aggregate_ranks=["5k", "1d"])
        self.original = {"schema": "policy_preparation_v1", "status": "completed", "model_queries": 0,
                         "protected_targets_decoded": False, "training_performed": False,
                         "selection_uses_targets_or_predictions": False,
                         "counts": {"fitting_games": 2, "fitting_rows": 8, "fixed_games": 1, "fixed_rows": 4},
                         "train_monitor": monitor, "epoch_validation": stopping,
                         "assessments": {"validation_development_komi13": assessment},
                         "fixed_assessment": assessment, "selection": {"retained": True}}
        save_json(self.root / "base-preparation.json", self.original)
        self.preparation_ref = base_data.reference(self.root / "base-preparation.json")

    def prepare(self):
        with mock.patch("kenggo.examples.replay_record", side_effect=AssertionError("Unexpected replay")):
            return data.prepare(self.preparation_ref, self.inputs, self.root / "history", fixture_only=True)

    def test_preparation_and_loaders_preserve_samples_labels_masks_and_base_pins(self):
        prepared = self.prepare()
        self.assertEqual(prepared["base_preparation"], self.preparation_ref)
        self.assertEqual(prepared["schema"], data.PREPARATION_VERSION)
        for name in ("counts", "fixed_assessment", "selection", "protected_targets_decoded", "model_queries"):
            self.assertEqual(prepared[name], self.original[name])
        base = base_data.load_training(self.inputs, fixture_only=True)
        loaded = data.load_training({**self.inputs, "history_training": prepared["history_training"]}, fixture_only=True)
        self.assertEqual(loaded.row_keys, base.row_keys)
        self.assertEqual(loaded.examples_sha256, base.examples_sha256)
        self.assertEqual(loaded.normalizer_sha256, base.normalizer_sha256)
        self.assertEqual(loaded.split_sha256, base.split_sha256)
        for name in set(base.inputs) - data.HISTORY_FIELDS.keys():
            np.testing.assert_array_equal(loaded.inputs[name], base.inputs[name])
        for name in base.labels:
            np.testing.assert_array_equal(loaded.labels[name], base.labels[name])
        self.assertEqual(loaded.inputs["history_actions"].shape, (8, 64))
        self.assertTrue(all(not array.flags.writeable for array in loaded.inputs.values()))
        batch, _ = loaded.batch(0, 3, 11)
        indices = loaded.indices(0, 3, 11)
        np.testing.assert_array_equal(batch["history_actions"].numpy(), loaded.inputs["history_actions"][indices])
        for name, purpose in (("train_monitor", "train_monitor"), ("epoch_validation", "epoch_validation")):
            diagnostic = data.load_diagnostic(prepared[name], purpose, base.normalizer_sha256, fixture_only=True)
            original = base_data.read(self.original[name])
            self.assertEqual(diagnostic.rows, tuple(original["rows"]))
            self.assertEqual(diagnostic.sha256, prepared[name]["sha256"])
            self.assertNotEqual(diagnostic.sha256, self.original[name]["sha256"])
            self.assertEqual(diagnostic.inputs["history_actions"].shape, (len(original["rows"]), 64))
            self.assertEqual(base_data.read(prepared[name])["base"], self.original[name])

    def test_corrupt_array_pin_and_sidecar_row_order_are_rejected(self):
        prepared = self.prepare()
        pin = prepared["history_training"]
        manifest = base_data.read(pin)
        changed = {**manifest, "row_keys_sha256": digest("different order")}
        save_json(self.root / "wrong-order.json", changed)
        with self.assertRaisesRegex(ValueError, "row order"):
            data.load_training({**self.inputs, "history_training": base_data.reference(self.root / "wrong-order.json")},
                               fixture_only=True)
        with base_data.path(manifest["arrays"]).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "pin"):
            data.load_training({**self.inputs, "history_training": pin}, fixture_only=True)

    def test_wrapper_cannot_change_rows_purpose_or_normalizer(self):
        prepared = self.prepare()
        wrapper = base_data.read(prepared["epoch_validation"])
        changed = {**wrapper, "rows": list(reversed(wrapper["rows"]))}
        save_json(self.root / "wrong-wrapper.json", changed)
        normalizer = self.inputs["normalizer"]["sha256"]
        with self.assertRaisesRegex(ValueError, "frozen diagnostic"):
            data.load_diagnostic(base_data.reference(self.root / "wrong-wrapper.json"), "epoch_validation", normalizer,
                                 fixture_only=True)
        with self.assertRaises(ValueError):
            data.load_diagnostic(prepared["epoch_validation"], "train_monitor", normalizer, fixture_only=True)
        with self.assertRaises(ValueError):
            data.load_diagnostic(prepared["epoch_validation"], "epoch_validation", digest("different"), fixture_only=True)

    def test_diagnostic_sidecar_cannot_be_swapped_between_samples(self):
        prepared = self.prepare()
        stopping = base_data.read(prepared["epoch_validation"])
        monitor = base_data.read(prepared["train_monitor"])
        save_json(self.root / "swapped.json", {**stopping, "history_sidecar": monitor["history_sidecar"]})
        with self.assertRaisesRegex(ValueError, "base sample"):
            data.load_diagnostic(base_data.reference(self.root / "swapped.json"), "epoch_validation",
                                 self.inputs["normalizer"]["sha256"], fixture_only=True)

    def test_unapproved_preparation_and_changed_fitting_counts_fail_before_writes(self):
        for name, change in (("protected", {"protected_targets_decoded": True}),
                             ("counts", {"counts": {**self.original["counts"], "fitting_rows": 9}})):
            filename = self.root / (name + ".json")
            save_json(filename, {**self.original, **change})
            with self.subTest(name=name), self.assertRaises(ValueError):
                data.prepare(base_data.reference(filename), self.inputs, self.root / name, fixture_only=True)
            self.assertFalse((self.root / name).exists())


if __name__ == "__main__":
    unittest.main()
