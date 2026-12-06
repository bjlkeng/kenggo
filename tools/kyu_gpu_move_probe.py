"""Compare saved CPU move decisions with CUDA on the same complete game prefixes."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from kenggo.calibration_matches import choose_for_margin
from kenggo.checkpoints import file_hash, read_json, save_json
from kenggo.encoding import Context, apply_normalizer, encode
from kenggo.go import Game, PASS
from kenggo.learned_agent import LearnedArtifacts, _normalizer, _weights
from kenggo.learner import ModelConfig, PopulationModel, model_inputs
from kenggo.matches import Decision, ExperimentBudget, MatchLimits, _Meter, _Worker
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng, search_move
from kenggo.rules_replay import dump_game, load_game


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/e4_kyu_calibration_v1.json"
CONFIG_PIN = "df3cd550bdae97a0fb8cbf447bd063a051f863c05a08dd128e6b243e051934f4"
SUMMARY = ROOT / "runs/e4-kyu-calibration-2026-12-03/publication/summary-v1.json"
SUMMARY_PIN = "9281275a63fc0c60e253e1a0d910419e4b78d85449580a25d9209b2416d653bb"
CHECKPOINT = "dfab61038b903c5803f9750a1993a133628977ee6ef3f411ee57b5ef568709b1"
RANKS = ("12k", "6k", "1k")
ROUNDS = 5
RESULT_DIR = ROOT / "runs/e4-cross-rank-preflight-2026-12-05/moves"


def now():
    return datetime.now(timezone.utc).isoformat()


class GpuPolicy:
    """Execute the pinned checkpoint on cuda:0, returning logits to the rules process."""

    def __init__(self, artifacts):
        self.device = torch.device("cuda:0")
        torch.set_num_threads(1)
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        self.artifacts = artifacts
        self.normalizer, _, self.komi = _normalizer(artifacts)
        with torch.random.fork_rng(devices=[], device_type="cpu"):
            model = PopulationModel(artifacts.model_config).float()
        _weights(artifacts, model)
        self.model = model.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def predict_raw_batch(self, tensors):
        arrays = {key: value.numpy() for key, value in tensors.items()}
        normalized = apply_normalizer(arrays, self.normalizer)
        inputs = {key: torch.from_numpy(value).to(self.device) for key, value in normalized.items()}
        logits, values = self.model(model_inputs(inputs, self.artifacts.model_config))
        if logits.device != self.device or values.device != self.device:
            raise RuntimeError("Policy and value outputs must be on cuda:0")
        logits, values = logits.cpu(), values.cpu()
        legal = tensors["legal"]
        if (logits.shape != legal.shape or values.shape != legal.shape[:1]
                or not torch.isfinite(logits[legal]).all() or not torch.isneginf(logits[~legal]).all()
                or not torch.isfinite(values).all() or (values.abs() > 1).any()):
            raise ValueError("Invalid learned policy or value")
        return logits, values

    def probabilities(self, games, ranks, *, validate_history=False):
        rows = []
        for game, rank in zip(games, ranks, strict=True):
            if game.komi_halfpoints not in self.komi:
                raise ValueError("Komi differs from checkpoint")
            if validate_history and load_game(dump_game(game)) != game:
                raise ValueError("Invalid full game history")
            context = Context(black_rank=rank) if game.position.to_play == "B" else Context(white_rank=rank)
            rows.append(encode(game, context, history=self.artifacts.model_config.history_input))
        tensors = {key: torch.from_numpy(np.stack([row[key] for row in rows])) for key in rows[0]}
        logits, _ = self.predict_raw_batch(tensors)
        return logits.double().softmax(dim=-1).tolist()


def load_gpu_policy():
    config = read_json(CONFIG, CONFIG_PIN)
    ref = config["base_request"]
    bundle = dict(read_json(ROOT / ref["path"], ref["sha256"])["learned_artifacts"])
    if bundle["checkpoint_sha256"] != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    bundle["model_config"] = ModelConfig(**bundle["model_config"])
    for key in ("checkpoint_manifest", "config_path", "normalizer_path"):
        bundle[key] = str(ROOT / bundle[key])
    return GpuPolicy(LearnedArtifacts(**bundle))


def freeze(directory):
    summary = read_json(SUMMARY, SUMMARY_PIN)
    arms = list(read_json(CONFIG, CONFIG_PIN)["arms"])
    rows = []
    for arm_index, arm in enumerate(arms):
        for rank_index, rank in enumerate(RANKS):
            color = "BW"[(arm_index + rank_index) % 2]
            entry, = [g for g in summary["games"]["screen"]
                      if (g["wave"], g["rank"], g["arm"], g["color"]) == (1, rank, arm, color)]
            record_ref = entry["record"]
            record = read_json(record_ref["path"], record_ref["sha256"])
            slot = record["slot"]
            slot_path = Path(record_ref["path"]).parents[1] / "slots" / (slot["id"] + ".json")
            receipt = json.loads(slot_path.read_text())
            if (not entry["verified"] or not receipt["verified"] or receipt["native"]["snapshot"] != record["snapshot"]
                    or receipt["record"] != record_ref or receipt["slot"] != slot or slot["candidate_color"] != color
                    or slot["arm"] != arm or record["candidate_profile"]["conditioning_rank"] != rank
                    or record["candidate_profile"]["checkpoint_sha256"] != CHECKPOINT):
                raise ValueError("Original record or native receipt differs from verified screen summary")
            decisions = [d for d in record["decisions"] if d["color"] == color
                         and d["move_index"] < record["actual_actions"] and type(d["action"]) is int]
            for numerator in (1, 3, 5):
                ordinal = (len(decisions) * numerator) // 6
                d = decisions[ordinal]
                rows.append({"arm": arm, "rank": rank, "color": color, "fraction": numerator / 6,
                             "candidate_ordinal": ordinal, "seed": slot["candidate_seed"], "move_index": d["move_index"],
                             "snapshot": d["snapshot"], "record": record_ref, "slot_sha256": file_hash(slot_path)})
    if len(set(r["snapshot"] for r in rows)) != len(rows):
        raise ValueError("Probe prefixes overlap")
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "sample.json", {"created": now(), "summary_sha256": SUMMARY_PIN,
              "checkpoint_sha256": CHECKPOINT, "config_sha256": CONFIG_PIN, "rounds": ROUNDS, "rows": rows})


def load_rows(sample, *, reconstruct):
    records = {}
    rows = {}
    for entry in sample["rows"]:
        ref = entry["record"]
        if ref["sha256"] not in records:
            records[ref["sha256"]] = read_json(ref["path"], ref["sha256"])
        record = records[ref["sha256"]]
        cpu, = [d for d in record["decisions"] if d["move_index"] == entry["move_index"]]
        state = None
        if reconstruct:
            state = Game.new(candidate_color=entry["color"])
            for color, action in record["state"]["moves"][:entry["move_index"]]:
                state = state.play(color, action)
            if state.snapshot != entry["snapshot"] or state.position.to_play != entry["color"]:
                raise ValueError("Reconstructed prefix differs from frozen CPU decision")
        if cpu["snapshot"] != entry["snapshot"]:
            raise ValueError("Wrong CPU decision")
        rows[entry["snapshot"]] = (entry, cpu, state)
    return rows


def cpu_score_cache(cpu):
    values = {}
    for leaf in cpu.get("search", {}).get("trajectories", ()):
        if leaf["kind"] == "exact":
            continue
        key = tuple(leaf["actions"])
        if leaf["kind"] == "prepass_estimate":
            key = key[:-1]
        if key in values and values[key] != leaf["white_score"]:
            raise ValueError("Conflicting reference values for the same leaf")
        values[key] = leaf["white_score"]
    return values


@dataclass(frozen=True)
class ProbeFactory:
    sample_path: str
    pin: str
    phase: str

    def __call__(self, profile, seed):
        return ProbePlayer(self.sample_path, self.pin, self.phase)


class ProbePlayer:
    def __init__(self, sample_path, pin, phase):
        self.phase = phase
        self.rows = load_rows(read_json(sample_path, pin), reconstruct=False)
        self.options = read_json(CONFIG, CONFIG_PIN)["arms"]
        self.client = load_gpu_policy()
        self.clients = {rank: RankedPolicy(self.client, rank) for rank in RANKS}
        self.cache = {key: cpu_score_cache(cpu) for key, (_, cpu, _) in self.rows.items()}
        self.raw_states = {}
        for snapshot, (entry, _, _) in self.rows.items():
            if entry["arm"] == "raw":
                rng = random.Random(entry["seed"])
                for _ in range(entry["candidate_ordinal"]):
                    rng.random()
                self.raw_states[snapshot] = rng.getstate()
        self.stack = ExitStack()
        self.client.probabilities([Game.new()], [RANKS[0]])
        if phase == "full":
            from kyu_gpu_engine import gpu_referee
            self.scorer = OneVisitScorer(self.stack.enter_context(gpu_referee()))
            self.scorer(Game.new())

    def choose(self, game):
        snapshot = game.snapshot
        entry, _, _ = self.rows[snapshot]
        arm, rank = entry["arm"], entry["rank"]
        if arm == "raw":
            rng = random.Random()
            rng.setstate(self.raw_states[snapshot])
            p, = self.client.probabilities([game], [rank], validate_history=True)
            action = rng.choices(range(PASS + 1), weights=p, k=1)[0]
            torch.cuda.synchronize()
            return Decision(action, 1, None)
        settings = self.options[arm]
        budget = SearchBudget(**{key: v for key, v in settings.items() if key != "margin_points"})
        if self.phase == "full":
            scorer = self.scorer
        else:
            def scorer(leaf):
                path = tuple(move.action for move in leaf.moves[entry["move_index"]:])
                return self.cache[snapshot][path]
        try:
            _, trace = search_move(game, self.clients[rank], scorer, budget, decision_rng(entry["seed"], game))
        except KeyError as e:
            if self.phase != "archived-leaves":
                raise
            return {"missing_archived_path": e.args[0]}
        action = choose_for_margin(trace, settings["margin_points"])
        torch.cuda.synchronize()
        return Decision(action, trace["policy_calls"], None, search=trace)

    def close(self):
        self.stack.close()


def compare(entry, cpu, result, cost):
    row = {"snapshot": entry["snapshot"], "arm": entry["arm"], "rank": entry["rank"],
           "ply": entry["move_index"], "cpu_action": cpu["action"], "cpu_wall": cpu["cost"]["wall_seconds"],
           "cpu_worker_cpu": cpu["cost"]["cpu_seconds"], "cpu_calls": cpu["network_calls"],
           "gpu_wall": cost["wall_seconds"]}
    if not isinstance(result, Decision):
        return {**row, "error": str(result)}
    row.update(gpu_action=result.action, gpu_calls=result.network_calls)
    if result.search is None:
        return row
    a, b = cpu["search"], result.search
    row.update(cpu_queries=a["score_queries"], gpu_queries=b["score_queries"],
               cpu_search=a, gpu_search=b)
    return row


def benchmark(directory, phase, label, rounds, pin):
    sample_file = directory / "sample.json"
    directory = directory / label
    directory.mkdir()
    rows = load_rows(read_json(sample_file, pin), reconstruct=True)
    limit = MatchLimits()
    for rep in range(1, rounds + 1):
        order = sorted(rows)
        random.Random(2026120506 + rep).shuffle(order)
        meter = _Meter(ExperimentBudget(1800, 1200, 32 * 1024**2))
        deadline = meter.started + meter.budget.wall_seconds
        worker = _Worker("agent", ProbeFactory(str(sample_file), pin, phase), {}, 0, meter)
        start = now()
        output = []
        initialization_seconds = None
        try:
            failure = worker.initialize(120, deadline)
            if failure:
                raise RuntimeError(f"Benchmark initialization failed: {failure}")
            ready = time.monotonic()
            initialization_seconds = ready - worker.started
            for key in order:
                entry, cpu, state = rows[key]
                result, cost = worker.call("choose", state, limit, limit.response_seconds, deadline)
                row = compare(entry, cpu, result, cost)
                if "gpu_action" in row and not state.legal_mask()[row["gpu_action"]]:
                    raise ValueError("GPU decision is illegal")
                output.append(row)
                if "error" in row and "missing_archived_path" not in row["error"]:
                    raise RuntimeError(f"Move failed: {row['error']}")
            print(f"{phase} pass {rep}: {len(output)} decisions in {time.monotonic()-ready:.1f}s", flush=True)
        finally:
            worker.close()
            resources = meter.cost()
            save_json(directory / f"round-{rep}.json", {
                "phase": phase, "round": rep, "started": start, "finished": now(),
                "initialization_seconds": initialization_seconds, "torch_version": torch.__version__,
                "affinity": sorted(os.sched_getaffinity(0)),
                "sample_sha256": pin, "tool_sha256": file_hash(__file__),
                "engine_tool_sha256": file_hash(Path(__file__).with_name("kyu_gpu_engine.py")) if phase == "full" else None,
                "gpu_seconds_upper_bound": resources["wall_seconds"], "resources": resources, "rows": output})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "archived-leaves", "full"))
    p.add_argument("--output", type=Path, default=RESULT_DIR)
    p.add_argument("--label")
    p.add_argument("--sample-sha256")
    p.add_argument("--rounds", type=int, default=ROUNDS)
    a = p.parse_args()
    if a.phase == "freeze":
        freeze(a.output)
        return
    if not a.label or Path(a.label).name != a.label or not a.sample_sha256 or not 1 <= a.rounds <= ROUNDS:
        p.error("Supply the frozen --sample-sha256, a unique output label and between one and five rounds")
    benchmark(a.output, a.phase, a.label, a.rounds, a.sample_sha256)


if __name__ == "__main__":
    main()
