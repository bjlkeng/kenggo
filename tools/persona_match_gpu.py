"""Route full-history decisions to the pinned policy for each color."""

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path

import torch

from kenggo.checkpoints import file_hash
from kenggo.kgs_source import RANKS as ENCODED_RANKS
from kenggo.rollout_search import RankedPolicy
from kyu_cross_rank_runtime import process_identity, read
import kyu_cross_rank_game as cross
from kyu_joint_game import JointGameWorker, _verify_fault_prefix
from kyu_joint_human import human_inputs, make_human
from rank_gap_retrain_gpu import warm
from tools import persona_joint_site as site
from tools.persona_matches import ROOT, RANKS, player_id

PREVIOUS = ROOT / "runs/e4-step-tune-2026-12-21/matches/freeze.json"
PRIOR_PIN = "ca6fc3c247022b00d6b5b4070d327e0d02e700b19975918f00b8e8b15e0654f1"
TABLE = "9b51cc3679d573ead043a4aa768bba132ca4d83c1affa26af8b9c923d8646621"
PROFILES = "a9764fba3cfaf7def69ac1a32b5f8219abb351bc581539d8444d421e73de56db"
JOINT_ORACLE = site.OUT / "review-fix/verified/oracle.json"
ORACLE_PIN = "d4feeb2ff5faa28be66585f18cede58a9fa1238c0fa3f7641b924792823b153b"
SCRATCH_ORACLE = Path(".cache/play/oracle.json")
SCRATCH_PIN = "8610ac9a6221b81802e52f8dae4a8a6e72e9b34ad2485ea0de2a221d732349b3"


def inputs():
    earlier = read(PREVIOUS, PRIOR_PIN)
    code = earlier["engine_code_sha256"]
    if (earlier["human_inputs"] != human_inputs() or earlier["normalizer"] != site.fit.read_cache()["normalizer"]
            or any(file_hash(p) != v for p, v in (code | earlier["human_inputs"]["files"]).items())
            or file_hash(site.SOURCE / "output/round-12.pt") != site.CHECKPOINT
            or file_hash(site.SOURCE / "later/output.pt") != TABLE
            or file_hash(site.SOURCE / "later/complete.json") != site.COMPLETE):
        raise ValueError("Model, engine or feature evidence has changed")
    site.scoring.check_complete(site.SEED)
    return earlier


class Broker:
    def __init__(self, ordinary):
        self.ordinary = ordinary
        self.artifacts = ordinary.artifacts
        self.model = site.scoring.final_policy(site.SEED, "output")
        self.codes = torch.load(site.SOURCE / "later/output.pt", weights_only=True,
                                map_location=site.DEVICE)["codes"][40]
        if self.codes.shape != (120, 8) or not self.codes.is_cuda or self.codes.dtype != torch.float32:
            raise ValueError("Expected all 120 fitted 40-game vectors")
        self.calls = Counter()

    @torch.inference_mode()
    def predict_raw_batch(self, tensors):
        data = tensors.copy()
        index = data.pop("controller").item()
        rank = ENCODED_RANKS[data["ranks"][0, 0].item() - 1]
        if (data["ranks"][0, 0].item() <= 0 or not data["rank_valid"][0, 0]
                or data["rank_valid"][0, 1] or rank not in RANKS
                or any(x.shape[0] != 1 for x in data.values())):
            raise ValueError("Expected one position with only mover rank visible")
        self.calls[index] += 1
        if index == -1:
            return self.ordinary.predict_raw_batch(data)
        if not 0 <= index < 120 or RANKS[index // 10] != rank:
            raise ValueError("Player vector from the wrong rank")
        row = {k: v[0].numpy() for k, v in data.items()}
        x = site.batch([row], self.ordinary.normalizer)
        logits = self.model(x, self.codes[index:index + 1])
        if not logits.is_cuda or logits.dtype != torch.float32:
            raise ValueError("Expected CUDA FP32")
        out = logits.cpu()
        if not torch.equal(out.isfinite(), data["legal"]) or not torch.isneginf(out[~data["legal"]]).all():
            raise ValueError("Bad legal scores")
        # RankedPolicy reads only logits. The joint model has no value output.
        return out, torch.zeros(1)


@dataclass
class Controller:
    client: object
    index: int

    @property
    def artifacts(self):
        return self.client.artifacts

    def predict_raw_batch(self, tensors):
        return self.client.predict_raw_batch(dict(tensors, controller=torch.tensor([self.index])))


def preflight(freeze_pin):
    previous = inputs()
    origin = dict(invocation=os.environ["INVOCATION_ID"], process=process_identity(os.getpid()))
    ordinary, evidence = warm(previous, freeze_pin, origin)
    client = Broker(ordinary)
    refs = read(SCRATCH_ORACLE, SCRATCH_PIN)["references"] + read(JOINT_ORACLE, ORACLE_PIN)
    errors = []
    for ref in refs:
        rank = ref["rank"]
        code = "original"
        if "persona" in ref:
            profiles, level, code = ref["persona"].split("/")
            if (profiles, level) != (PROFILES, rank):
                raise ValueError("Unexpected reference pack")
            if code == "default":
                continue
        row = site.inputs(ref["moves"], rank)
        routed = Controller(client, player_id(rank, code))
        logits, _ = routed.predict_raw_batch({k: torch.from_numpy(x[None]) for k, x in row.items()})
        errors.append(max(abs(actual - expected) for actual, expected in zip(logits[0].tolist(), ref["logits"],
                                                                           strict=True) if expected is not None))
    if set(client.calls) != set(range(-1, 120)) or max(errors) >= .001:
        raise ValueError(f"Preflight predictions differ from browser fixtures: {max(errors)}")
    evidence.update(joint=site.CHECKPOINT, table=TABLE, profiles=PROFILES, references=len(errors),
                    max_logit_error=max(errors), pid=os.getpid())
    client.calls.clear()
    return client, evidence


class Worker(JointGameWorker):
    schema = "persona"

    def choose_arm(self, slot, game, rngs, arm):
        code = slot["players"][game.position.to_play]
        rank = slot["rank"]
        index = player_id(rank, code)
        self.policies[rank] = RankedPolicy(Controller(self.client, index), rank)
        return dict(super().choose_arm(slot, game, rngs, arm), controller=index)

    @staticmethod
    def verify_choice(slot, game, row, rng, settings):
        code = slot["players"][game.position.to_play]
        if code != "human" and row["controller"] != player_id(slot["rank"], code):
            raise ValueError("Wrong network or player vector for this turn")
        JointGameWorker.verify_choice(slot, game, row, rng, settings)

    def engine_identity(self):
        return dict(cross._identity(self.referee, site.CHECKPOINT), comparison=PRIOR_PIN, table=TABLE)

    @staticmethod
    def check_identity(slot, identity):
        JointGameWorker.check_identity(slot, identity, site.CHECKPOINT)
        if identity["comparison"] != PRIOR_PIN or identity["table"] != TABLE:
            raise ValueError("Wrong comparison or vector table")


@dataclass
class Factory:
    path: Path
    pin: str
    slots: list

    def __call__(self, client):
        if file_hash(self.path / "freeze.json") != self.pin:
            raise ValueError("Game freeze changed")
        catalog = {s["id"]: s for s in self.slots}
        worker = Worker(self.path, self.pin, catalog, {}, cross.gpu_referee(), human=None)
        worker.client = client
        try:
            worker.engine_identity()
            if any("human" in s["players"].values() for s in self.slots):
                worker.human = make_human()
            return worker
        except BaseException:
            worker.close()
            raise


def replay(path, slot, pin, signature, checker):
    receipt = cross.verify_game(path, slot, pin, signature["receipt_sha256"], referee=checker, worker_type=Worker)
    if (receipt["pid"], receipt["invocation_id"]) != (signature["pid"], signature["invocation"]):
        raise ValueError("Wrong worker or service invocation")
    if not receipt["verified"]:
        _verify_fault_prefix(cross._folder(path, slot), slot, receipt, checker, Worker)
    if checker.analysis is not None:
        raise ValueError("Offline verifier attempted inference")
    return receipt
