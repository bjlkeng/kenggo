"""Export the pinned scratch policy, without optimizer, value head or game data."""

from hashlib import sha256
from pathlib import Path
import json

from kenggo.checkpoints import read_json
from kenggo.learned_agent import LearnedArtifacts, _normalizer, _weights
from kenggo.learner import ModelConfig, PopulationModel

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist/play"
SOURCE = ROOT / "manifests/e4_scratch_light_calibration_inputs_v1.json"
PIN = "7c58600213cdd044544250172db4bea47c083b91534e432b1dc1b456658219d6"


def artifacts():
    data = read_json(SOURCE, PIN)["model_and_engines"]

    def path(name):
        return ROOT / "runs" / data[name]["path"].split("/runs/")[1]

    return LearnedArtifacts(
        checkpoint_manifest=path("checkpoint"), checkpoint_sha256=data["checkpoint"]["sha256"],
        config_path=path("config"), config_sha256=data["config"]["sha256"],
        provenance_sha256=data["provenance"]["sha256"], normalizer_path=path("normalizer"),
        normalizer_sha256=data["normalizer"]["sha256"], examples_sha256=data["examples_sha256"],
        model_config=ModelConfig(**data["model"]),
    )


def encode_weights(state):
    weights = bytearray()
    shapes = {}
    for name, tensor in state.items():
        if name.startswith("value."):
            continue
        if tensor.ndim == 4:
            tensor = tensor.permute(2, 3, 1, 0)
        elif tensor.ndim == 2 and name != "rank_embedding.weight":
            tensor = tensor.T
        shapes[name] = list(tensor.shape)
        weights.extend(tensor.numpy().astype("<f4", copy=False).tobytes())
    return weights, shapes


def export():
    bundle = artifacts()
    normalizer, _, _ = _normalizer(bundle)
    model = PopulationModel(bundle.model_config)
    _weights(bundle, model)
    weights, shapes = encode_weights(model.state_dict())
    digest = sha256(weights).hexdigest()
    DIST.mkdir(parents=True, exist_ok=True)
    (DIST / f"{digest}.bin").write_bytes(weights)
    (DIST / "policy.json").write_text(json.dumps({
        "sha256": digest, "shapes": shapes, "checkpoint": bundle.checkpoint_sha256,
        "normalizer": normalizer, "normalizerHash": bundle.normalizer_sha256,
    }))
    print(f"Policy {digest}  {len(weights):,} bytes")


if __name__ == "__main__":
    export()
