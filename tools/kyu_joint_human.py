"""Run the raw KataGo Human SL opponent for joint calibration on one RTX 3090."""

from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import time

from kenggo.go import Game, canonical, digest
from kenggo.katago_human import (ENGINE_CONTEXT, ENGINE_REVISION, ENGINE_VERSION, HumanProfile,
                                 ReferenceError, decode_human_policy, human_policy_request)
from kenggo.katago_referee import _Budget, _JsonProcess, _file_sha, _json
from kyu_gpu_engine import MODEL, PROFILE, PROFILE_SHA256, ROOT, RUNTIME, gpu_referee
from kyu_parallel_judge import AFFINITY, affinities


DEVICE = "NVIDIA GeForce RTX 3090"
OVERRIDES = "cudaDeviceToUse=0,cudaUseFP16=false"
HUMAN_PROFILE = ROOT / "manifests/katago_human_profile_v1.json"
HUMAN_PROFILE_SHA = "f78423b5ba58485a7ffeee38bb7b39fcb7c797083f69c1389112ed1e04863d5b"
CONFIG = ROOT / "configs/katago_human_v1.cfg"
HUMAN_MODEL = ROOT / ".cache/katago-human/b18c384nbt-humanv0.bin.gz"
ENGINE = RUNTIME / "usr/bin/katago"
FILES = {
    ENGINE: "7ff543f6bc73a99616bdb98df249133e5f5d30768cbd646e05568b45eab105ea",
    MODEL: "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4",
    HUMAN_MODEL: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
    CONFIG: "458d11b4559397e29c2e91503bbfafdcb9f15fe79a8edb11a71ad6d07ce76ecb",
    HUMAN_PROFILE: HUMAN_PROFILE_SHA,
    PROFILE: PROFILE_SHA256,
}
MODELS = [
    {"name": MODEL.relative_to(ROOT).as_posix(), "internalName": "b10c128-s1141046784-d204142634",
     "maxBatchSize": 1, "usesHumanSLProfile": False, "usingFP16": "false", "version": 8},
    {"name": HUMAN_MODEL.relative_to(ROOT).as_posix(), "internalName": "b18c384nbt-humanv0",
     "maxBatchSize": 1, "usesHumanSLProfile": True, "usingFP16": "false", "version": 15},
]
RANKS = tuple(f"{rank}k" for rank in range(12, 0, -1))
LIMITS = {"nodes": 1, "cpu_seconds": 30, "wall_seconds": 45, "request_bytes": 65536,
          "response_bytes": 1024**2, "stderr_bytes": 256 * 1024}


def human_inputs():
    return {"schema": "kyu_joint_human_inputs_v1", "device": DEVICE, "backend": "CUDA",
            "precision": "FP32", "visible_devices": "0", "nvidia_tf32_override": "0",
            "files": {path.relative_to(ROOT).as_posix(): pin for path, pin in FILES.items()},
            "config_override": OVERRIDES, "version": ENGINE_VERSION, "git_hash": ENGINE_REVISION,
            "source_context": dict(ENGINE_CONTEXT), "ranks": list(RANKS),
            "policy": "humanPolicy", "temperature": 1, "max_visits": 1, "pass_correction": False}


INPUTS_SHA = digest(human_inputs())


def _request(game, rank):
    if (not isinstance(game, Game) or game.origin != "empty" or game.status != "playing"
            or game.komi_halfpoints != 13 or rank not in RANKS):
        raise ReferenceError("Expected an ordinary playing game with 6.5 komi and a 12k to 1k rank")
    return human_policy_request(game, rank, f"human-{rank}-{game.snapshot}")


def _wire(request):
    return (canonical(request) + "\n").encode()


def human_context(game, rank):
    """Rebuild the submitted query from the old position during offline move verification."""
    request = _request(game, rank)
    return {"rank": rank, "color": game.position.to_play, "ply": len(game.moves),
            "snapshot": game.snapshot, "inputs_sha256": INPUTS_SHA,
            "request_sha256": hashlib.sha256(_wire(request)).hexdigest()}


def check_human_identity(identity):
    """Validate saved startup evidence without inspecting live processes."""
    roles = {"worker", "human_engine"}
    if (identity.get("inputs_sha256") != INPUTS_SHA or identity.get("device") != DEVICE
            or identity.get("version") != ENGINE_VERSION or identity.get("git_hash") != ENGINE_REVISION
            or canonical(identity.get("models")) != canonical(MODELS)):
        raise ReferenceError("Wrong Human SL engine, models, or precision")
    pids = identity.get("pids", {})
    masks = identity.get("affinities", {})
    if (pids.keys() != roles or masks.keys() != roles
            or any(type(pid) is not int or pid <= 0 for pid in pids.values())
            or len(set(pids.values())) != len(roles)
            or any(value != [sorted(AFFINITY)] for value in masks.values())):
        raise ReferenceError("Human SL CPU affinity or process identity differs")
    startup = identity.get("cuda_startup", [])
    device_line = "Cuda backend thread 0: Found GPU " + DEVICE + " memory "
    expected = [f"Cuda backend thread 0: Model version {model['version']} useFP16 = false useNHWC = "
                for model in MODELS]
    if (not isinstance(startup, list) or not all(isinstance(line, str) for line in startup)
            or sum(line.startswith(device_line) for line in startup) != 2
            or not all(any(line.startswith(prefix) for line in startup) for prefix in expected)):
        raise ReferenceError("CUDA startup failed to attest both models on the RTX 3090 in FP32")


class _HumanOpponent:
    def __init__(self):
        if set(os.sched_getaffinity(0)) != AFFINITY or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise ReferenceError("Human SL requires four assigned cores and CUDA_VISIBLE_DEVICES=0")
        profile = HumanProfile.load(HUMAN_PROFILE, HUMAN_PROFILE_SHA).data
        for path, field in ((HUMAN_MODEL, "human_model"), (CONFIG, "config")):
            if _file_sha(path) != FILES[path] or profile["artifacts"][field] != FILES[path]:
                raise ReferenceError(f"Human SL file hash differs for {path.name}")
        with gpu_referee() as reference:
            artifacts = reference.settings["artifacts"]
            if (artifacts["engine"] != FILES[ENGINE] or artifacts["model"] != FILES[MODEL]
                    or profile["artifacts"]["main_model"] != FILES[MODEL]
                    or reference.settings["cuda_device_name"] != DEVICE):
                raise ReferenceError("CUDA engine or main model differs from the frozen inputs")
            environment = dict(os.environ)
            environment.pop("LD_PRELOAD", None)
            environment.update(LD_LIBRARY_PATH=":".join(str(RUNTIME / d) for d in reference.settings["library_dirs"]),
                               NVIDIA_TF32_OVERRIDE="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                               MKL_NUM_THREADS="1")
        command = [str(ENGINE), "analysis", "-config", str(CONFIG), "-override-config", OVERRIDES,
                   "-model", str(MODEL), "-human-model", str(HUMAN_MODEL)]
        self._process = _JsonProcess(command, env=environment)
        self.last_query = None
        try:
            self._identity = self._startup()
            check_human_identity(self._identity)
        except BaseException:
            self.close()
            raise

    def _exchange(self, request):
        if self._process is None:
            raise ReferenceError("Human SL process is closed")
        raw = _wire(request)
        budget = _Budget(LIMITS, lambda: time.process_time() + self._process.cpu_seconds(),
                         gpu_reserved=True)
        if len(raw) > LIMITS["request_bytes"]:
            raise ReferenceError("Human SL request exceeds the wire budget")
        reply = self._process.exchange(raw, budget)
        result = _json(reply)
        if (not isinstance(result, dict) or result.get("id") != request["id"]
                or {"error", "warning"} & result.keys()):
            raise ReferenceError("Human SL returned an error, warning or stale reply")
        return result, reply

    def _startup(self):
        version, _ = self._exchange({"id": "joint-version", "action": "query_version"})
        models, _ = self._exchange({"id": "joint-models", "action": "query_models"})
        if version.get("action") != "query_version" or models.get("action") != "query_models":
            raise ReferenceError("Expected the Human SL version and model inventories")
        inventory = [{**model, "name": Path(model["name"]).relative_to(ROOT).as_posix()}
                     for model in models["models"]]
        prefix = "Cuda backend thread 0: "
        stderr = self._process.stderr_tail.decode("utf-8", errors="strict").splitlines()
        pids = {"worker": os.getpid(), "human_engine": self._process.process.pid}
        return {"inputs_sha256": INPUTS_SHA, "device": DEVICE, "version": version["version"],
                "git_hash": version["git_hash"], "models": inventory, "pids": pids,
                "affinities": {name: [list(m) for m in affinities(pid)] for name, pid in pids.items()},
                "cuda_startup": [prefix + line.split(prefix, 1)[1] for line in stderr if prefix in line]}

    def identity(self):
        return deepcopy(self._identity)

    def probabilities(self, game, rank):
        request = _request(game, rank)
        self.last_query = None
        try:
            result, wire_reply = self._exchange(request)
            prediction = decode_human_policy(game, rank, request["id"], result, game.legal_mask())
            mass = math.fsum(prediction.policy)
            weights = tuple(p / mass for p in prediction.policy)
            self.last_query = {"response_sha256": hashlib.sha256(wire_reply).hexdigest(),
                               "human_policy_sha256": digest(prediction.raw_policy),
                               "weights_sha256": digest(weights)}
            return weights
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._process is not None:
            self._process.close()
            self._process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def make_human():
    return _HumanOpponent()
