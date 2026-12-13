"""Check the saved zero-step tensors against a fresh CPU initialization, without inference."""

import argparse
import json
from pathlib import Path

import torch

from kenggo.checkpoints import file_hash, read_json
from kenggo.learner import ModelConfig, PopulationModel
from kenggo.rank_gap_study import SCRATCH
from kyu_cross_rank_runtime import clock_identity, create
from rank_gap_retrain_gpu import tensor_digest
from report_rank_gap_scratch import INPUTS
from report_rank_gap_retrain import pinned, ref, scoped_path


def weights(record):
    checkpoint = record["checkpoint"]
    manifest = pinned(checkpoint)
    path = scoped_path(checkpoint).with_name("state.pt")
    if manifest["file"] != path.name or file_hash(path) != manifest["sha256"]:
        raise ValueError("Checkpoint payload differs from the recorded interval")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if any(manifest[k] != payload[k] for k in ("version", "step", "config_sha256", "provenance_sha256")):
        raise ValueError("Checkpoint metadata disagrees with its state payload")
    return payload


def audit(run):
    if run.name != SCRATCH.name:
        raise ValueError("Expected the scratch run")
    design = pinned(INPUTS)
    zero_ref = ref(run / "training/interval-00.json")
    zero = pinned(zero_ref)
    config = pinned(zero["config"])
    source = pinned(design["training_source"])
    provenance = pinned(zero["provenance"])
    warm_selected = pinned(pinned(design["warm_release"])["selected"])
    warm_zero = pinned(warm_selected["intervals"][0])
    warm = weights(warm_zero)
    actual = weights(zero)
    seed = design["training"]["seed"]
    params = config["parameters"]
    if (config["budget_id"] != "kenggo-ydo.25" or params["initialization"] != "seeded_random"
            or params["initialization_seed"] != seed or params["optimizer"] != "fresh AdamW"
            or set(config["inputs"]).intersection(("initial_checkpoint", "initial_config", "initial_provenance"))
            or provenance["source"]["commit"] != source["commit"]
            or actual["config_sha256"] != zero["config"]["sha256"]
            or actual["provenance_sha256"] != zero["provenance"]["sha256"]
            or zero["interval"] != 0 or zero["updates"] != 0 or zero["lifetime_updates"] != 0
            or zero["previous_interval"] is not None or actual["step"] != 0
            or any(actual["progress"][k] != 0 for k in ("interval", "sampler_step", "lifetime_updates", "lifetime_examples"))
            or actual["optimizer"]["state"] or warm["step"] != 156_252
            or actual["scheduler"] is not None or actual["scaler"] is not None
            or config["inputs"]["normalizer"]["sha256"] != warm_selected["normalizer"]["sha256"]
            or config["inputs"]["additions"]["sha256"] != design["expanded_data"]["sha256"]):
        raise ValueError("Expected empty optimizer state, zero lifetime, and the common expanded data")
    torch.manual_seed(seed)
    expected = PopulationModel(ModelConfig(**params["model"])).state_dict()
    actual_hash, expected_hash, warm_hash = map(tensor_digest, (actual["model"], expected, warm["model"]))
    if actual_hash != expected_hash or actual_hash == warm_hash:
        raise ValueError("The saved tensors must match the seeded constructor and differ from the warm start")
    return {**clock_identity(), "schema": "rank_gap_scratch_start_audit_v1", "design": INPUTS,
            "zero_interval": zero_ref, "warm_zero_interval": warm_selected["intervals"][0],
            "checkpoint": zero["checkpoint"], "config": zero["config"], "provenance": zero["provenance"],
            "source": design["training_source"], "seed": seed, "tensors_checked": len(expected),
            "saved_weights_sha256": actual_hash, "seeded_constructor_sha256": expected_hash,
            "warm_zero_weights_sha256": warm_hash, "scratch_adamw_states": len(actual["optimizer"]["state"]),
            "warm_adamw_states": len(warm["optimizer"]["state"]), "lifetime": actual["progress"],
            "execution": provenance["environment"], "verifier": ref(__file__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.run.resolve())
    create(args.output, result)
    print(json.dumps({k: result[k] for k in ("saved_weights_sha256", "tensors_checked", "scratch_adamw_states")}))
