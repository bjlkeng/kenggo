"""Small CPU checks for ordered move visibility and parent prediction preservation."""

import copy
import unittest

import torch

from kenggo import continuation_training as worker, history_recipe
from kenggo.checkpoints import restore_rng, rng_state, seed_all
from kenggo.go import PASS
from kenggo.learner import ModelConfig, PopulationModel
from kenggo.supervised import train_step
from test_learner import model_inputs
from test_supervised import labels


def history_inputs(inputs=None, *, length=64):
    inputs = copy.deepcopy(model_inputs() if inputs is None else inputs)
    count = len(inputs["board"])
    inputs.update(history_actions=torch.full((count, 64), -1, dtype=torch.int16),
                  history_colors=torch.zeros((count, 64), dtype=torch.int8),
                  history_valid=torch.zeros((count, 64), dtype=torch.bool))
    if length:
        inputs["history_actions"][:, -length:] = torch.arange(length, dtype=torch.int16)
        inputs["history_colors"][:, -length:] = torch.tensor(
            [1 if index % 2 == 0 else -1 for index in range(length)], dtype=torch.int8)
        inputs["history_valid"][:, -length:] = True
    return inputs


class HistoryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.addCleanup(restore_rng, rng_state())
        seed_all(83)

    def test_all_windows_preserve_parent_predictions_with_zero_added_weights(self):
        parent = PopulationModel(ModelConfig(blocks=1, channels=16)).eval()
        before = copy.deepcopy(parent.state_dict())
        raw = model_inputs()
        with torch.no_grad():
            expected = parent(raw)
        for length in (0, 8, 16, 32, 64):
            with self.subTest(history=length):
                model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=length)).eval()
                state = model.state_dict()
                added = set(state) - set(before)
                self.assertEqual(added, {"history_stem.weight", "history_metadata.weight"} if length else set())
                self.assertTrue(all(torch.count_nonzero(state[key]) == 0 for key in added))
                state.update(before)
                model.load_state_dict(state)
                with torch.no_grad():
                    actual = model(history_inputs(raw))
                for first, second in zip(expected, actual):
                    torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(ModelConfig().to_dict(), {"blocks": 8, "channels": 128, "rank_conditioned": True})

    def test_older_valid_moves_are_invisible_but_recent_move_order_and_pass_matter(self):
        model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=16)).eval()
        with torch.no_grad():
            model.history_stem.weight.normal_(0, 0.03)
            model.history_metadata.weight.normal_(0, 0.03)
        original = history_inputs()
        older = copy.deepcopy(original)
        older["history_actions"][:, :-16] = PASS
        older["history_colors"][:, :-16] *= -1
        with torch.no_grad():
            expected, actual = model(original), model(older)
        for first, second in zip(expected, actual):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        for change in ("order", "pass", "color"):
            modified = copy.deepcopy(original)
            if change == "order":
                modified["history_actions"][:, -16:] = modified["history_actions"][:, -16:].flip(1)
            elif change == "pass":
                modified["history_actions"][:, -1] = PASS
            else:
                modified["history_colors"][:, -1] *= -1
            with self.subTest(change=change), torch.no_grad():
                self.assertFalse(torch.equal(model(modified)[0], expected[0]))

    def test_pass_and_padding_have_distinct_signed_and_validity_features(self):
        model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=8))
        empty = history_inputs(length=0)
        passed = copy.deepcopy(empty)
        passed["history_actions"][:, -1] = PASS
        passed["history_colors"][:, -1] = -1
        passed["history_valid"][:, -1] = True
        with torch.no_grad():
            model.history_metadata.weight[0, 7] = 1
            model.history_metadata.weight[1, 15] = 1
            self.assertTrue((model._history(empty) == 0).all())
            features = model._history(passed)
            self.assertTrue((features[:, 0] == -1).all())
            self.assertTrue((features[:, 1] == 1).all())
            passed["history_actions"][:, -1] = 7
            self.assertTrue((model._history(passed)[:, 0] == 0).all())
            model.history_metadata.weight.zero_()
            model.history_stem.weight[0, -1, 1, 1] = 1
            spatial = model._history(passed)
            self.assertTrue((spatial[:, 0, 0, 7] == -1).all())
            self.assertEqual(int(torch.count_nonzero(spatial)), len(passed["board"]))

    def test_invalid_history_payloads_and_noncanonical_padding_fail(self):
        model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=8))
        changes = (
            lambda x: x["history_actions"].__setitem__((0, -1), -1),
            lambda x: x["history_actions"].__setitem__((0, -1), PASS + 1),
            lambda x: x["history_colors"].__setitem__((0, -1), 0),
            lambda x: x["history_actions"].__setitem__((0, 0), 0),
            lambda x: x["history_colors"].__setitem__((0, 0), -1),
            lambda x: x["history_valid"].__setitem__((0, -1), False),
            lambda x: x.update(history_actions=x["history_actions"].int()),
        )
        for change in changes:
            inputs = history_inputs(length=8)
            change(inputs)
            with self.subTest(change=change), self.assertRaises(ValueError):
                model(inputs)
        for config in ({"history_input": 8}, {"history": 8}, {"history_input": 64, "history": 17},
                       {"history_input": True}, {"history_input": 64, "history": True}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                ModelConfig(**config)

    def test_history_learns_from_policy_with_no_outcome_gradient_or_value_head_update(self):
        first = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=8))
        second = copy.deepcopy(first)
        before = copy.deepcopy(first.state_dict())
        optimizers = [worker._policy_optimizer(model, history_recipe.DEFAULTS) for model in (first, second)]
        inputs = history_inputs()
        inputs["history_actions"][:, -1] = PASS
        for model, optimizer, outcome in zip((first, second), optimizers, ((1, 1), (-1, -1))):
            train_step(model, optimizer, inputs, labels(values=outcome), clock_dropout=0, value_weight=0)
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
            if name.startswith("value."):
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in first.value.parameters()))
        self.assertGreater(float(first.history_stem.weight.grad.abs().sum()), 0)
        self.assertGreater(float(first.history_metadata.weight.grad.abs().sum()), 0)
        self.assertGreater(int(torch.count_nonzero(first.history_stem.weight)), 0)


if __name__ == "__main__":
    unittest.main()
