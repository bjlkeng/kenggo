import unittest
from types import SimpleNamespace

import torch

from kenggo.rank_diagnostics import compare_policies, first_drop


class RankDiagnosticTests(unittest.TestCase):
    def test_drop_uses_regular_checkpoints_and_learned_color(self):
        scores = {0: 0.0, 19: -9.0, 20: -6.0, 40: -1.0, 60: -8.0, 80: -9.0}
        self.assertEqual(first_drop(scores, "W"), (40, 60))
        self.assertIsNone(first_drop(scores, "B"))
        self.assertIsNone(first_drop({0: 6.0, 40: -1.0, 60: -2.0}, "W"))

    def test_rank_swap_preserves_other_inputs_and_excludes_illegal_actions(self):
        inputs = {"ranks": torch.tensor([[1, 7]]), "rank_valid": torch.tensor([[True, True]]),
                  "legal": torch.zeros(1, 362, dtype=torch.bool)}
        inputs["legal"][0, [0, 361]] = True
        original = {k: v.clone() for k, v in inputs.items()}
        def predict(changed, *, normalizer_sha256):
            self.assertEqual(normalizer_sha256, "fit")
            self.assertEqual(changed["ranks"][0, 1], 7)
            self.assertTrue(torch.equal(changed["legal"], original["legal"]))
            logits = torch.full((1, 362), float("-inf"))
            logits[0, 0], logits[0, 361] = changed["ranks"][0, 0], 0
            return logits, None
        model = SimpleNamespace(artifacts=SimpleNamespace(normalizer_sha256="fit"), predict_batch=predict)
        row, = compare_policies(model, inputs, [0], normalized=True)
        self.assertTrue(all(torch.equal(v, original[k]) for k, v in inputs.items()))
        self.assertEqual(set(row["top"].values()), {0})
        self.assertGreater(row["total_variation"]["12k/1k"], 0)
        with self.assertRaisesRegex(ValueError, "legal"):
            list(compare_policies(model, inputs, [1], normalized=True))
