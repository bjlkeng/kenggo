import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from kenggo import rank_gap_retrain as retrain
from kenggo.checkpoints import load_checkpoint, save_json
from kenggo.continuation_data import read, reference
from kenggo.supervised import TrainingData


class RankGapTrainingTests(unittest.TestCase):
    def test_exposure_uses_actual_indices_across_a_sampler_boundary(self):
        games = [{"source_url": "a", "start": 4, "stop": 6}, {"source_url": "b", "start": 6, "stop": 7}]
        passes = {}
        presented = retrain._add_exposure(passes, np.array([5, 6, 5, 0]), 5, 4, 7)
        exposure = retrain._exposure(passes, games, 4, 7)
        self.assertEqual(presented, 3)
        self.assertEqual(exposure["presented_examples"], 4)
        self.assertEqual(exposure["unique_added_rows"], 2)
        self.assertEqual([(game["presented_rows"], game["unique_rows"]) for game in exposure["games"]],
                         [(2, 1), (1, 1)])
        self.assertEqual([(epoch["sampler_epoch"], epoch["added_rows"]) for epoch in exposure["sampler_epochs"]],
                         [(0, 2), (1, 1)])

    def test_cuda_worker_rejects_a_cpu_environment(self):
        with patch.dict(os.environ), patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "pinned CUDA"):
                retrain._cuda()

    def test_missing_additions_leave_the_run_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                retrain.run(root, "a" * 64)
            self.assertEqual(list(root.iterdir()), [])

    def test_new_games_must_fill_the_complete_training_suffix(self):
        with patch.multiple(retrain, BASE_ROWS=2, NEW_ROWS=3, NEW_GAMES=2):
            games = [{"source_url": "a", "start": 2, "stop": 3, "rows": 1},
                     {"source_url": "b", "start": 3, "stop": 5, "rows": 2}]
            additions = {"base_rows": 2, "added_rows": 3, "total_rows": 5, "games": games}
            self.assertEqual(retrain._new_games(additions), games)
            games[1]["start"] = 2
            with self.assertRaisesRegex(ValueError, "contiguous"):
                retrain._new_games(additions)

    def test_fixed_selection_and_explicit_recovery_keep_the_committed_cursor(self):
        # Exercise files, sampler, checkpoint restoration and publication while stubbing GPU operations.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").mkdir()
            games = [{"source_url": "a", "start": 2, "stop": 3, "rows": 1},
                     {"source_url": "b", "start": 3, "stop": 4, "rows": 1}]
            pin = save_json(root / "data" / "additions.json",
                            {"base_rows": 2, "added_rows": 2, "total_rows": 4, "games": games})
            dummy = root / "original.json"
            save_json(dummy, {})
            ref = reference(dummy)
            original = {"inputs": {key: ref for key in (
                "data", "split", "rules", "canonical", "profile", "examples", "normalizer",
                "normalization_split", "normalization_examples", "history_training", "train_monitor",
                "epoch_validation")}}
            records = [{"checkpoint": {**ref, "config": ref, "provenance": ref}, "metrics": ref,
                        "rate": 0.0003 if i <= 10 else 0.0003 * 0.3} for i in range(13)]
            data = TrainingData({"row": np.arange(4)}, {}, ("old-a", "old-b", "new-a", "new-b"),
                                "1" * 64, ref["sha256"], "2" * 64)
            loader = types.SimpleNamespace(load_training=lambda base, additions: data)
            device = torch.device("cpu")
            completed_steps = []
            stop = True

            def restore(checkpoint, config, provenance, device):
                model = torch.nn.Linear(1, 1, bias=False)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0)
                if checkpoint == ref:
                    model.weight.data.zero_()
                    state = {"step": retrain.START_STEP, "progress": {
                        "sampler_step": 0, "completed_rounds": 0, "lifetime_updates": retrain.START_STEP,
                        "initial_evaluation_complete": True, "partial_round": {"updates": 0}, "lifetime_examples": 40}}
                else:
                    state = load_checkpoint(checkpoint["path"], checkpoint["sha256"], model, optimizer,
                                            config_sha256=config["sha256"], provenance_sha256=provenance["sha256"])
                return model, optimizer, state

            def measured_step(model, optimizer, inputs, labels, *, clock_dropout, value_weight):
                step = int(model.weight.item()) + 1
                if step == 6 and stop:
                    raise RuntimeError("simulated worker interruption")
                self.assertEqual((clock_dropout, value_weight), (0.1, 0.0))
                model.weight.data.add_(1)
                completed_steps.append((step, inputs["row"].tolist(), optimizer.param_groups[0]["lr"]))
                return {"examples": 2, "loss": 2., "policy_loss": 2., "value_loss": 1.,
                        "policy_count": 2, "value_count": 2, "clock_missing_count": 1}

            def metric(model, diagnostic, *, batch_size, device):
                return {"nll": 1. + int(model.weight.item()), "top1": 0.25, "scope": diagnostic}

            with (patch.multiple(retrain, BASE_ROWS=2, NEW_ROWS=2, NEW_GAMES=2, INTERVAL_UPDATES=2, BATCH=2),
                  patch.dict(sys.modules, {"kenggo.rank_gap_training_data": loader}),
                  patch.object(retrain, "_cuda", return_value=(device, {"device_name": "test fixture"})),
                  patch.object(retrain, "_source", return_value={"package_sha256": "3" * 64}),
                  patch.object(retrain, "_original_run", return_value=(ref, original, records)),
                  patch.object(retrain, "_diagnostics", return_value={
                      "train_monitor": "train_monitor", "epoch_validation": "epoch_validation"}),
                  patch.object(retrain, "_load_weights", side_effect=restore),
                  patch.object(retrain, "train_step", side_effect=measured_step),
                  patch.object(retrain, "evaluate_epoch", side_effect=metric),
                  patch.object(torch.cuda, "synchronize")):
                with self.assertRaisesRegex(RuntimeError, "worker interruption"):
                    retrain.run(root, pin)
                output = root / "training"
                self.assertFalse((output / "selected.json").exists())
                self.assertTrue((output / "attempts/001/outcome.json").is_file())
                last = reference(output / "interval-02.json")
                with self.assertRaises(FileExistsError):
                    retrain.run(root, pin)
                with self.assertRaisesRegex(ValueError, "latest committed interval"):
                    retrain.run(root, pin, resume_interval_sha256="f" * 64)
                stop = False
                selection = retrain.run(root, pin, resume_interval_sha256=last["sha256"])
                self.assertEqual(last, reference(output / "interval-02.json"))
                with self.assertRaises(FileExistsError):
                    retrain.run(root, pin, resume_interval_sha256=selection["intervals"][-1]["sha256"])
            self.assertEqual([item[0] for item in completed_steps], [*range(1, 6), *range(5, 25)])
            self.assertEqual(completed_steps[4], completed_steps[5])
            self.assertEqual(completed_steps[-1][2], 0.0003 * 0.3)
            self.assertEqual(len(selection["intervals"]), 13)
            self.assertEqual(selection["updates"], 24)
            self.assertEqual(selection["lifetime_updates"], retrain.START_STEP + 24)
            first, last = read(selection["intervals"][0]), read(selection["intervals"][-1])
            self.assertEqual(first["validation"]["nll"], 1.)
            self.assertEqual(last["validation"]["nll"], 25.)
            self.assertEqual(last["checkpoint"], selection["checkpoint"])
            self.assertEqual(last["online_training"]["presented_examples"], 4)
            self.assertEqual(last["new_game_exposure"]["added_rows"], 2)
            self.assertEqual(len(read(selection["resources"])["attempts"]), 2)
            self.assertEqual(selection, json.loads((output / "selected.json").read_text()))


if __name__ == "__main__":
    unittest.main()
