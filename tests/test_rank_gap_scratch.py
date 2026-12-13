import unittest
from unittest.mock import patch

import torch
from kenggo import rank_gap_retrain as fit
from kenggo.checkpoints import restore_rng, rng_state


class ScratchInitializationTests(unittest.TestCase):
    def test_seeded_start_has_fresh_parameters_and_no_optimizer_history(self):
        self.addCleanup(restore_rng, rng_state())
        with patch.object(fit, "load_checkpoint", side_effect=AssertionError("read a checkpoint")):
            model, optimizer = fit._fresh_weights(torch.device("cpu"))
            other, second = fit._fresh_weights(torch.device("cpu"))
        self.assertEqual(optimizer.state_dict()["state"], {})
        self.assertEqual(second.state_dict()["state"], {})
        self.assertTrue(all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items()))
        self.assertFalse(any(p.requires_grad for p in model.value.parameters()))
