"""Frozen policy-only continuation settings for the recent-move comparison."""

import math

from kenggo.policy_recipe import update_schedule, stopped, validate_schedule


RECIPE = "e3_history_training_v1"
DEFAULTS = {"learning_rate": 0.0003, "weight_decay": 0.0, "value_loss_weight": 0.0,
            "lr_factor": 0.3, "lr_patience": 2, "min_lr": 0.000001,
            "min_rounds": 8, "patience": 6, "max_rounds": 48}
TRIALS = tuple({"id": f"history-{length}", "history": length} for length in (0, 8, 32, 64))


def validate(params):
    if (any(type(params[key]) not in (int, float) or not math.isfinite(params[key])
            or params[key] != value for key, value in DEFAULTS.items())
            or any(type(params[key]) is not int for key in
                   ("lr_patience", "min_rounds", "patience", "max_rounds"))):
        raise ValueError("History trials require their common policy-only optimizer and stopping recipe")
