"""Legacy frozen workers keep their supported dictionaries and rank contract."""

from copy import deepcopy
import unittest

from kenggo import baseline_training as training
from kenggo.learner import ModelConfig


class ModelConfigCompatibilityTests(unittest.TestCase):
    def cases(self):
        model = {"blocks": 1, "channels": 16, "rank_conditioned": True}
        base = {"seed": 20261114, "parameters": {**training.RECIPE, "epochs": 1, "batch_size": 4,
                "training_rows": 8, "save_epochs": [0, 1], "device": "cpu", "model": model}}
        expanded = {"seed": 20261118, "parameters": {"recipe": training.EXPANDED_RECIPE, "updates": 2,
            "batch_size": 4, "learning_rate": .001, "clock_dropout": .1, "training_rows": 8,
            "save_updates": [0, 2], "device": "cpu", "torch_threads": 1, "model": model,
            "inference_contract": training.INFERENCE_CONTRACT, "training_komi_halfpoints": [1, 13]}}
        return (("base", base, training._base_parameters),
                ("expanded", expanded, training._expanded_parameters))

    def test_legacy_zero_history_dictionaries_remain_supported_by_training_workers(self):
        expected = ModelConfig(blocks=1, channels=16)
        canonical = expected.to_dict()
        for name, original, validate in self.cases():
            for model in (canonical, {**canonical, "history_input": 0, "history": 0}, expected.__dict__):
                config = deepcopy(original)
                config["parameters"]["model"] = model
                with self.subTest(recipe=name, model=model):
                    self.assertEqual(validate(config, True), expected)

    def test_frozen_training_recipes_reject_the_new_rank_treatment(self):
        for name, original, validate in self.cases():
            config = deepcopy(original)
            config["parameters"]["model"]["target_rank_only"] = True
            with self.subTest(recipe=name), self.assertRaises(ValueError):
                validate(config, True)
