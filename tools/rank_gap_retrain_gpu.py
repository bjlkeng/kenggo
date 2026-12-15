"""Bind the game broker and each worker to the retrained policy's actual weights."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import math

import torch

from kenggo.checkpoints import VERSION, json_bytes, read_json
from kenggo.encoding import Context, encode
from kenggo.go import Game
from kenggo.learned_agent import LearnedArtifacts
from kenggo.learner import ModelConfig
from kenggo.rank_gap_study import ACTIVE, SCRATCH
from kenggo.rollout_search import OneVisitScorer
import kyu_cross_rank_game as cross
from kyu_cross_rank_runtime import clock_identity, process_identity
from kyu_gpu_engine import gpu_referee
from kyu_gpu_move_probe import GpuPolicy
from kyu_joint_game import JointGameFactory, JointGameWorker
from kyu_joint_human import check_human_identity, make_human


ROOT = Path(__file__).resolve().parents[1]
MODEL = ModelConfig(history=16, history_input=64, target_rank_only=True)
PROBE_RANKS = ("12k", "1k")


def tensor_digest(tensors):
    h = sha256()
    for name, tensor in sorted(tensors.items()):
        data = tensor.detach().contiguous().cpu().numpy()
        h.update(json_bytes([name, str(data.dtype), list(data.shape)]))
        h.update(data.tobytes())
    return h.hexdigest()


def checkpoint_identity(ref):
    path = ROOT / ref["path"]
    manifest = read_json(path, ref["sha256"])
    if manifest["version"] != VERSION or manifest["file"] != "state.pt":
        raise ValueError("Expected a training checkpoint with a state.pt payload")
    raw = path.with_name("state.pt").read_bytes()
    if sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Checkpoint state differs from its manifest")
    payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    for key in ("version", "config_sha256", "provenance_sha256", "step"):
        if payload[key] != manifest[key]:
            raise ValueError("Checkpoint payload differs from its manifest")
    return manifest, tensor_digest(payload["model"])


def selected_policy(run, selected, old_checkpoint):
    refs = {k: selected[k] for k in ("checkpoint", "config", "provenance", "normalizer")}
    for ref in refs.values():
        if set(ref) != {"path", "sha256"}:
            raise ValueError("Expected pinned training artifacts")
    if not (ROOT / refs["checkpoint"]["path"]).resolve().is_relative_to((run / "training/checkpoints").resolve()):
        raise ValueError("The selected checkpoint must come from this training run")
    config = read_json(ROOT / refs["config"]["path"], refs["config"]["sha256"])
    read_json(ROOT / refs["provenance"]["path"], refs["provenance"]["sha256"])
    read_json(ROOT / refs["normalizer"]["path"], refs["normalizer"]["sha256"])
    manifest, weights = checkpoint_identity(refs["checkpoint"])
    _, old_weights = checkpoint_identity(old_checkpoint)
    if (selected["status"] != "completed" or len(selected["intervals"]) != 13
            or selected["original_interval_12"]["sha256"] != old_checkpoint["sha256"]
            or selected["additions"] != config["inputs"]["additions"]):
        raise ValueError("Expected the completed fit on the expanded KGS training set")
    scratch = run.name == SCRATCH.name
    if scratch:
        zero = selected["intervals"][0]
        initial = read_json(ROOT / zero["path"], zero["sha256"])
        if (initial["lifetime_updates"] != 0 or initial["updates"] != 0
                or selected.get("initialization") != "seeded_random"
                or config["parameters"].get("initialization") != "seeded_random"
                or "initial_checkpoint" in config["inputs"]):
            raise ValueError("Scratch checkpoint lacks its random initialization at zero updates")
    interval = selected["intervals"][-1]
    last = read_json(ROOT / interval["path"], interval["sha256"])
    if (any(last[k] != selected[k] for k in ("interval", "updates", "lifetime_updates", "checkpoint", "config", "provenance"))
            or weights == old_weights or refs["checkpoint"]["sha256"] == old_checkpoint["sha256"]
            or manifest["config_sha256"] != refs["config"]["sha256"]
            or manifest["provenance_sha256"] != refs["provenance"]["sha256"]
            or config["inputs"]["normalizer"]["sha256"] != refs["normalizer"]["sha256"]
            or ModelConfig(**config["parameters"]["model"]) != MODEL
            or (selected["interval"], selected["updates"], selected["lifetime_updates"]) != (12, 93756, 93756 if scratch else 250008)
            or manifest["step"] != selected["lifetime_updates"]):
        raise ValueError("Selected weights, training identity or scheduled update count differ")
    return {**refs, "state_sha256": manifest["sha256"], "weights_sha256": weights,
            "old_weights_sha256": old_weights, "model": MODEL.to_dict(),
            "examples_sha256": config["inputs"]["examples"]["sha256"],
            **{key: selected[key] for key in ("interval", "updates", "lifetime_updates")}}


class MatchPolicy(GpuPolicy):
    def predict_raw_batch(self, tensors):
        if any(t.shape[0] != 1 for t in tensors.values()):
            raise ValueError("Each match inference must use exactly one position")
        logits, values = super().predict_raw_batch(tensors)
        if logits.dtype != torch.float32 or values.dtype != torch.float32:
            raise ValueError("The policy and value must use FP32")
        return logits, values


def probe(client):
    position = Game.new().play("B", 180)
    result = {}
    for rank in PROBE_RANKS:
        row = encode(position, Context(white_rank=rank), history=client.artifacts.model_config.history_input)
        tensors = {name: torch.from_numpy(values[None]) for name, values in row.items()}
        logits, value = client.predict_raw_batch(tensors)
        result[rank] = tensor_digest({"policy": logits, "value": value})
    return result


def expected_broker(frozen):
    return {**{name + "_sha256": frozen[name]["sha256"]
               for name in ("selected", "checkpoint", "config", "provenance", "normalizer")},
            "state_sha256": frozen["state_sha256"], "weights_sha256": frozen["weights_sha256"],
            "backend": "cuda:0", "device": cross.DEVICE, "precision": "FP32", "batch": 1}


def validate_preflight(data, frozen, pin, origin):
    broker = data["broker"]
    if (data["freeze_sha256"] != pin or data["invocation"] != origin["invocation"]
            or broker["pid"] != origin["process"]["pid"] or broker["start_ticks"] != origin["process"]["start_ticks"]
            or any(broker[k] != v for k, v in expected_broker(frozen).items())
            or data["probe_snapshot"] != Game.new().play("B", 180).snapshot
            or not math.isfinite(data["one_visit_score"])
            or set(broker["probes"]) != set(PROBE_RANKS)
            or not all(re.fullmatch("[0-9a-f]{64}", x) for x in broker["probes"].values())
            or broker["probes"]["12k"] == broker["probes"]["1k"]):
        raise ValueError("Policy broker or rank probes differ from the selected game inputs")
    check_human_identity(data["human_identity"])
    cross._check_identity(data["referee_identity"], broker["checkpoint_sha256"])
    if (data["human_identity"]["pids"]["worker"] != broker["pid"]
            or data["referee_identity"]["pids"]["worker"] != broker["pid"]):
        raise ValueError("GPU preflight engines belong to a different broker")
    return broker


def warm(frozen, pin, origin):
    if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != cross.DEVICE
            or sorted(os.sched_getaffinity(0)) != list(ACTIVE.cpus) or os.environ.get("CUDA_VISIBLE_DEVICES") != "0"
            or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"):
        raise RuntimeError("Expected one visible RTX 3090 and the assigned CPU set")
    artifacts = LearnedArtifacts(
        checkpoint_manifest=str(ROOT / frozen["checkpoint"]["path"]), checkpoint_sha256=frozen["checkpoint"]["sha256"],
        config_path=str(ROOT / frozen["config"]["path"]), config_sha256=frozen["config"]["sha256"],
        provenance_sha256=frozen["provenance"]["sha256"], normalizer_path=str(ROOT / frozen["normalizer"]["path"]),
        normalizer_sha256=frozen["normalizer"]["sha256"], examples_sha256=frozen["examples_sha256"],
        model_config=ModelConfig(**frozen["model"]))
    client = MatchPolicy(artifacts)
    state = client.model.state_dict()
    if (client.model.training or client.device != torch.device("cuda:0")
            or any(t.device != client.device or (t.is_floating_point() and t.dtype != torch.float32)
                   for t in state.values()) or tensor_digest(state) != frozen["weights_sha256"]
            or 13 not in client.komi):
        raise ValueError("Loaded GPU model differs from the selected weights or game contract")
    pid = os.getpid()
    broker = {**expected_broker(frozen), "pid": pid, "start_ticks": process_identity(pid)["start_ticks"],
              "probes": probe(client)}
    position = Game.new().play("B", 180)
    with make_human() as human:
        human.probabilities(position, PROBE_RANKS[0])
        human_identity, human_query = human.identity(), human.last_query
    with gpu_referee() as referee:
        score = OneVisitScorer(referee)(position)
        referee_identity = cross._identity(referee, artifacts.checkpoint_sha256)
    torch.cuda.synchronize(client.device)
    data = {**clock_identity(), "freeze_sha256": pin, "invocation": origin["invocation"],
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "probe_snapshot": position.snapshot, "broker": broker, "human_identity": human_identity,
            "human_query": human_query, "one_visit_score": score, "referee_identity": referee_identity}
    validate_preflight(data, frozen, pin, origin)
    return client, data


class RetrainedWorker(JointGameWorker):
    schema = "rank_gap_retrain"

    def __init__(self, *args, broker, **kwargs):
        super().__init__(*args, **kwargs)
        self.broker = broker
        self.probes = None

    def warm(self):
        self.probes = probe(next(iter(self.policies.values())).client)
        if self.probes != self.broker["probes"]:
            raise ValueError("Worker's live policy and value differ from the selected GPU broker")
        self.engine_identity()

    def engine_identity(self):
        identity = cross._identity(self.referee, self.broker["checkpoint_sha256"])
        return {**identity, "broker": self.broker, "worker_probes": self.probes}

    @staticmethod
    def check_identity(slot, identity):
        broker = identity["broker"]
        JointGameWorker.check_identity(slot, identity, broker["checkpoint_sha256"])
        if broker["pid"] in identity["pids"].values() or identity["worker_probes"] != broker["probes"]:
            raise ValueError("Worker policy probe or GPU broker identity differs")


@dataclass(frozen=True)
class RetrainedFactory(JointGameFactory):
    broker: dict

    def make_worker(self, catalog, policies, referee):
        return RetrainedWorker(self.run_path, self.freeze_sha256, catalog, policies, referee,
                               human=None, broker=self.broker)
