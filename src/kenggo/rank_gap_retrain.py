"""Repeat the fixed first 12 own-rank intervals on the expanded KGS training set."""

import argparse
from datetime import datetime, timezone
import fcntl
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import time

import numpy as np
import torch

from kenggo.checkpoints import (file_hash, json_bytes, json_hash, load_checkpoint, read_json,
                                save_checkpoint, save_json, seed_all)
from kenggo.continuation_data import read, reference
from kenggo.continuation_training import _policy_optimizer, evaluate_epoch
from kenggo.history_data import load_diagnostic
from kenggo.history_recipe import RECIPE
from kenggo.learner import ModelConfig, PopulationModel
from kenggo.supervised import train_step
from kenggo.rank_gap_study import SCRATCH


ORIGINAL_MANIFEST = "manifests/e2_own_rank_v1.json"
ORIGINAL_SHA256 = "5809bff0d69b8b3130ca69492765f7dfbb57b741167e2865b62b232dc64c0dd4"
MODEL = ModelConfig(history_input=64, history=16, target_rank_only=True)
BASE_ROWS, NEW_ROWS, NEW_GAMES = 3_999_997, 17_840, 87
START_STEP, INTERVALS, INTERVAL_UPDATES, BATCH, SEED = 156_252, 12, 7_813, 128, 20261129
CPU_SET = {0, 1, 2, 3, 6, 7, 8, 9}
VERSION = "rank_gap_retraining_v1"


def _original_run():
    release = {"path": str(Path(ORIGINAL_MANIFEST).resolve()), "sha256": ORIGINAL_SHA256}
    sealed = read(release)
    study = read(sealed["summary"])
    trial, = study["trials"]
    if study["status"] != "completed" or trial["id"] != "target-rank-16":
        raise ValueError("Expected the completed own-rank run")
    records = []
    for interval in range(INTERVALS + 1):
        item = trial["training"][interval]
        stage = item["stage"]
        worker = read(stage["summary"])
        commit_ref, = worker["commits"]
        commit = read(commit_ref)
        metric = read(commit["metrics"])
        checkpoint = commit["checkpoint"]
        rate = metric["learning_rate_used"]
        if (item["epoch"] != interval or commit["round"] != interval or metric["round"] != interval
                or stage["status"] != "completed" or worker["status"] != "completed"
                or checkpoint["config"] != stage["config"] or checkpoint["provenance"] != stage["provenance"]
                or metric["sampler_step"] != interval * INTERVAL_UPDATES
                or checkpoint["step"] != START_STEP + metric["sampler_step"]
                or rate != (0.0003 if interval <= 10 else 0.0003 * 0.3)):
            raise ValueError("The original committed training interval differs from the comparison recipe")
        records.append({"checkpoint": checkpoint, "metrics": commit["metrics"], "rate": rate})
    if records[-1]["checkpoint"] != sealed["selected_trial"]["selected"]:
        raise ValueError("The old playing profile must be the original interval-12 checkpoint")
    config = read(records[0]["checkpoint"]["config"])
    if (config["seed"] != SEED or config["parameters"]["model"] != MODEL.to_dict()
            or config["parameters"]["recipe"] != RECIPE or config["parameters"]["training_rows"] != BASE_ROWS):
        raise ValueError("The original initialization or fitting recipe changed")
    return release, config, records


def _source():
    package = Path(__file__).resolve().parent
    modules = {p.name: file_hash(p) for p in sorted(package.glob("*.py"))}
    root = package.parents[1]
    commit = (subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                       text=True, timeout=10).strip() if (root / ".git").exists() else None)
    return {"package_path": str(package), "module_sha256": modules,
            "package_sha256": json_hash(modules), "commit": commit}


def _cuda():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
    if (os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8" or os.environ["NVIDIA_TF32_OVERRIDE"] != "0"
            or not set(os.sched_getaffinity(0)) <= CPU_SET
            or platform.python_version() != "3.12.13" or torch.__version__ != "2.15.0+cu132"
            or np.__version__ != "2.5.4" or not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise ValueError("Use the pinned CUDA environment, one visible RTX 3090 and the four-core affinity")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    if name != "NVIDIA GeForce RTX 3090":
        raise ValueError("Training requires the RTX 3090")
    return device, {"backend": "CUDA", "precision": "FP32", "device": str(device), "device_name": name,
                    "torch": str(torch.__version__), "python": platform.python_version(), "numpy": np.__version__,
                    "cudnn": torch.backends.cudnn.version(), "cuda_build": torch.version.cuda,
                    "cpu_affinity": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
                    "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}


def _cuda_outputs(model, inputs, outputs):
    if any(value.device != torch.device("cuda:0") or value.dtype != torch.float32 for value in outputs):
        raise ValueError("Policy and value outputs must both be FP32 CUDA tensors")


def _checkpoint_ref(bundle):
    return {key: bundle[key] for key in ("path", "sha256")}


def _load_weights(checkpoint, config, provenance, device):
    model = PopulationModel(MODEL).to(device)
    optimizer = _policy_optimizer(model, {"learning_rate": 0.0003, "weight_decay": 0.0})
    state = load_checkpoint(checkpoint["path"], checkpoint["sha256"], model, optimizer,
                            config_sha256=config["sha256"], provenance_sha256=provenance["sha256"])
    if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
            or not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark
            or torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32
            or any(parameter.dtype != torch.float32 or parameter.device != device for parameter in model.parameters())
            or any(parameter.requires_grad for parameter in model.value.parameters())):
        raise ValueError("The saved training state must restore deterministic FP32 and the frozen value head")
    model.register_forward_hook(_cuda_outputs)
    return model, optimizer, state


def _fresh_weights(device):
    seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = PopulationModel(MODEL).to(device)
    optimizer = _policy_optimizer(model, {"learning_rate": 0.0003, "weight_decay": 0.0})
    if optimizer.state:
        raise ValueError("Fresh AdamW must have no accumulated moments")
    model.register_forward_hook(_cuda_outputs)
    return model, optimizer


def _new_games(additions):
    if (additions["base_rows"], additions["added_rows"], additions["total_rows"], len(additions["games"])) != (
            BASE_ROWS, NEW_ROWS, BASE_ROWS + NEW_ROWS, NEW_GAMES):
        raise ValueError("The expanded fit must append all 87 admitted training games")
    cursor, sources = BASE_ROWS, []
    for game in additions["games"]:
        if (type(game["rows"]) is not int or game["rows"] < 1 or game["start"] != cursor
                or game["stop"] != cursor + game["rows"]):
            raise ValueError("Each added game must occupy one contiguous interval of training rows")
        sources.append(game["source_url"])
        cursor = game["stop"]
    if cursor != additions["total_rows"] or sources != sorted(set(sources)):
        raise ValueError("Added game ranges must cover the entire ordered suffix")
    return additions["games"]


def _diagnostics(inputs, data, games):
    result = {}
    for name, count in (("train_monitor", 52), ("epoch_validation", 577)):
        diagnostic = load_diagnostic(inputs[name], name, data.normalizer_sha256)
        if len({row["source_url"] for row in diagnostic.rows}) != count:
            raise ValueError("The original diagnostic game count changed")
        result[name] = diagnostic
    monitor, validation = (result[key].rows for key in ("train_monitor", "epoch_validation"))
    if ({row["source_url"] for row in validation}
            & ({row["source_url"] for row in monitor} | {game["source_url"] for game in games})):
        raise ValueError("Validation games overlap training")
    missing = {row["row_key"] for row in monitor}
    held_out = {row["row_key"] for row in validation}
    for key in data.row_keys:
        if key in held_out:
            raise ValueError("Validation rows entered training")
        missing.discard(key)
    if missing:
        raise ValueError("Train-monitor rows left the fitting data")
    return result


def _add_exposure(passes, indices, offset, base_rows, total_rows):
    """Count only rows from completed updates, splitting a batch at each sampler epoch boundary."""
    added = 0
    while len(indices):
        epoch, within = divmod(offset, total_rows)
        take = min(total_rows - within, len(indices))
        part = indices[:take]
        new = part[part >= base_rows] - base_rows
        if epoch not in passes:
            passes[epoch] = (np.zeros(total_rows - base_rows, dtype=np.int64), 0)
        counts, shown = passes[epoch]
        np.add.at(counts, new, 1)
        passes[epoch] = counts, shown + take
        added += len(new)
        offset += take
        indices = indices[take:]
    return added


def _exposure(passes, games, base_rows, total_rows):
    def summarize(counts, presented):
        by_game = []
        for game in games:
            seen = counts[game["start"] - base_rows:game["stop"] - base_rows]
            by_game.append({"source_url": game["source_url"], "presented_rows": int(seen.sum()),
                            "unique_rows": int(np.count_nonzero(seen))})
        return {"presented_examples": presented, "added_rows": int(counts.sum()),
                "unique_added_rows": int(np.count_nonzero(counts)), "games": by_game}
    total = np.zeros(total_rows - base_rows, dtype=np.int64)
    epochs = []
    for epoch, (counts, shown) in sorted(passes.items()):
        total += counts
        epochs.append({"sampler_epoch": epoch, **summarize(counts, shown)})
    return {**summarize(total, sum(shown for _, shown in passes.values())), "sampler_epochs": epochs}


def _train_interval(model, optimizer, data, games, start_step, attempt, report, device):
    path = attempt / f"minibatches-{start_step // INTERVAL_UPDATES + 1:02d}.jsonl"
    policy_sum = value_sum = 0.0
    counts = {"policy_count": 0, "value_count": 0, "clock_missing_count": 0}
    passes = {}
    with path.open("xb") as stream:
        for step in range(start_step, start_step + INTERVAL_UPDATES):
            inputs, labels = data.batch(step, BATCH, SEED, device=device, full_batch=True)
            report["attempted_step"] = step + 1
            batch = train_step(model, optimizer, inputs, labels, clock_dropout=0.1, value_weight=0.0)
            torch.cuda.synchronize(device)
            if (batch["examples"] != BATCH or any(not math.isfinite(batch[name])
                    for name in ("loss", "policy_loss", "value_loss"))):
                raise ValueError("An update returned an incomplete batch or nonfinite loss")
            report["completed_step"] = step + 1
            # TrainingData retains the exact permutations used by data.batch, including at a boundary.
            indices = data.indices(step, BATCH, SEED, full_batch=True)
            added = _add_exposure(passes, indices, step * BATCH, BASE_ROWS, len(data))
            stream.write(json_bytes({"step": step + 1, "added_rows": added, **batch}))
            for name in counts:
                counts[name] += batch[name]
            policy_sum += batch["policy_loss"] * batch["policy_count"]
            value_sum += batch["value_loss"] * batch["value_count"]
            if (step + 1) % 128 == 0:
                stream.flush()
                _progress(attempt, report, "training")
        stream.flush()
        os.fsync(stream.fileno())
    exposure = _exposure(passes, games, BASE_ROWS, len(data))
    return {"updates": INTERVAL_UPDATES, "presented_examples": INTERVAL_UPDATES * BATCH, **counts,
            "policy_loss": policy_sum / counts["policy_count"],
            "value_loss": value_sum / counts["value_count"] if counts["value_count"] else None,
            "policy_sum": policy_sum, "value_sum": value_sum,
            "added_rows": exposure["added_rows"], "minibatches": reference(path)}, exposure


def _configuration(release, original, records, additions_ref, data):
    base = original["inputs"]
    keys = ("data", "split", "rules", "canonical", "profile", "examples", "normalizer",
            "normalization_split", "normalization_examples", "history_training", "train_monitor", "epoch_validation")
    inputs = {key: {"path": str(Path(base[key]["path"]).resolve()), "sha256": base[key]["sha256"]} for key in keys}
    start = records[0]["checkpoint"]
    inputs.update(additions=additions_ref, original_run=release, initial_checkpoint=_checkpoint_ref(start),
                  initial_config=start["config"], initial_provenance=start["provenance"],
                  cuda_environment=reference("environments/cuda/requirements.lock"))
    return {"version": "experiment_config_v1", "purpose": "expanded-own-rank-training",
            "comparison": "rank-gap-training-and-light-direct", "arm": "expanded-target-rank-16",
            "budget_id": "kenggo-ydo.24", "seed": SEED, "inputs": inputs, "parameters": {
                "recipe": RECIPE, "model": MODEL.to_dict(), "device": "cuda", "batch_size": BATCH,
                "round_updates": INTERVAL_UPDATES, "selected_interval": INTERVALS,
                "selection": "fixed interval 12 at the previous playing profile's update count",
                "optimizer": "AdamW restored from original interval zero",
                "learning_rates": [record["rate"] for record in records[1:]],
                "weight_decay": 0.0, "clock_dropout": 0.1, "value_loss_weight": 0.0,
                "value_head": "frozen", "rank_input": "saved target-rank mask; opponent slot removed",
                "history": "newest 16 previously played moves in the 64-slot sidecar",
                "sampling": "full 128-row batches across seeded permutations, starting at sampler step zero",
                "base_rows": BASE_ROWS, "added_rows": NEW_ROWS, "added_games": NEW_GAMES,
                "training_rows": len(data), "combined_examples_sha256": data.examples_sha256,
                "combined_split_sha256": data.split_sha256, "training_komi_halfpoints": [1, 13],
                "inference_contract": "komi_comparison_v1"}}


def _chain(output, resume_pin, start_step=START_STEP):
    paths = sorted(output.glob("interval-*.json"))
    if resume_pin is None:
        if paths:
            raise ValueError("A fresh run cannot contain earlier training intervals")
        return []
    if not paths or file_hash(paths[-1]) != resume_pin:
        raise ValueError("Resume requires the supplied SHA-256 of the latest committed interval")
    chain = []
    for index, path in enumerate(paths):
        ref = reference(path)
        record = read(ref)
        checkpoint = record["checkpoint"]
        manifest = read(checkpoint)
        if (index > INTERVALS or path.name != f"interval-{index:02d}.json" or record["schema"] != VERSION
                or record["interval"] != index or record["updates"] != index * INTERVAL_UPDATES
                or record["lifetime_updates"] != start_step + index * INTERVAL_UPDATES
                or manifest["step"] != record["lifetime_updates"] or record["previous_interval"] != (
                    chain[-1] if chain else None)
                or not Path(checkpoint["path"]).resolve().is_relative_to(output / "checkpoints")
                or manifest["config_sha256"] != record["config"]["sha256"]
                or manifest["provenance_sha256"] != record["provenance"]["sha256"]):
            raise ValueError("The committed training interval chain is incomplete or inconsistent")
        if index:
            log = record["online_training"]["minibatches"]
            if file_hash(log["path"]) != log["sha256"]:
                raise ValueError("The committed minibatch log changed")
        chain.append(ref)
    return chain


def _progress(attempt, report, phase):
    report["phase"] = phase
    state = {key: value for key, value in report.items() if key not in ("start_monotonic", "start_cpu")}
    wall = time.monotonic() - report["start_monotonic"]
    state["costs"] = {"wall_seconds": wall, "cpu_seconds": time.process_time() - report["start_cpu"],
                      "allocated_gpu_seconds": wall}
    state["utc"] = datetime.now(timezone.utc).isoformat()
    save_json(attempt.parents[1] / "progress.json", state, replace=True)
    return state


def _resources(attempt_root):
    attempts = []
    for attempt in sorted(attempt_root.iterdir()):
        outcome_ref = reference(attempt / "outcome.json")
        attempts.append({"outcome": outcome_ref, **read(outcome_ref)["costs"]})
    return {"scope": "worker startup through interval publication; includes failed attempts",
            "gpu_accounting": "entire allocated worker wall time, including data loading and validation",
            "attempts": attempts, "total": {k: sum(a[k] for a in attempts) for k in
                                           ("wall_seconds", "cpu_seconds", "allocated_gpu_seconds")}}


def _record(path, value, *, resume=False):
    if resume:
        pin = json_hash(value)
        read_json(path, pin)
    else:
        pin = save_json(path, value)
    return {"path": str(path.resolve()), "sha256": pin}


def _execute(output, attempt, report, additions_ref, games, chain, *, scratch=False):
    from kenggo.rank_gap_training_data import load_training

    device, runtime = _cuda()
    source = _source()
    release, original, records = _original_run()
    _progress(attempt, report, "loading training data")
    data = load_training(original["inputs"], additions_ref)
    if len(data) != BASE_ROWS + NEW_ROWS or data.normalizer_sha256 != original["inputs"]["normalizer"]["sha256"]:
        raise ValueError("The expanded fitting data or original normalizer is inconsistent")
    diagnostics = _diagnostics(original["inputs"], data, games)
    config = _configuration(release, original, records, additions_ref, data)
    start_step = 0 if scratch else START_STEP
    if scratch:
        for key in ("initial_checkpoint", "initial_config", "initial_provenance"):
            del config["inputs"][key]
        config.update(purpose="expanded-own-rank-scratch-training", arm="scratch-target-rank-16",
                      budget_id="kenggo-ydo.25")
        config["parameters"].update(initialization="seeded_random", initialization_seed=SEED,
                                    optimizer="fresh AdamW", selection="fixed interval 12 after 93756 updates from zero")
    config_ref = _record(output / "config.json", config, resume=bool(chain))
    provenance = {"version": "experiment_provenance_v1", "inputs": config["inputs"], "source": source,
                  "environment": runtime, "original_intervals": records}
    provenance_ref = _record(output / "provenance.json", provenance, resume=bool(chain))
    start = records[0]["checkpoint"]
    if chain:
        prev = read(chain[-1])
        if prev["config"] != config_ref or prev["provenance"] != provenance_ref:
            raise ValueError("Recovery would change the training configuration or its inputs")
        model, optimizer, restored = _load_weights(prev["checkpoint"], config_ref, provenance_ref, device)
        cursor = restored["progress"]
        if (restored["step"] != prev["lifetime_updates"] or cursor["sampler_step"] != prev["updates"]
                or cursor["interval"] != prev["interval"] or cursor["schema"] != VERSION):
            raise ValueError("The restored checkpoint cursor differs from the committed interval")
        initial_examples = cursor["lifetime_examples"] - prev["updates"] * BATCH
        report.update(completed_step=prev["updates"], attempted_step=prev["updates"], last_committed_interval=chain[-1])
    elif scratch:
        model, optimizer = _fresh_weights(device)
        initial_examples = 0
    else:
        model, optimizer, restored = _load_weights(_checkpoint_ref(start), start["config"], start["provenance"], device)
        cursor = restored["progress"]
        if (restored["step"] != START_STEP or cursor["sampler_step"] != 0 or cursor["completed_rounds"] != 0
                or cursor["lifetime_updates"] != START_STEP or not cursor["initial_evaluation_complete"]
                or cursor["partial_round"]["updates"] != 0 or optimizer.param_groups[0]["lr"] != records[0]["rate"]):
            raise ValueError("Training must start from the committed original own-rank interval zero")
        initial_examples = cursor["lifetime_examples"]
    for interval in range(len(chain), INTERVALS + 1):
        report["interval"] = interval
        rate = records[interval]["rate"]
        optimizer.param_groups[0]["lr"] = rate
        updates = interval * INTERVAL_UPDATES
        online = None
        exposure = _exposure({}, games, BASE_ROWS, len(data))
        if interval:
            _progress(attempt, report, "training")
            online, exposure = _train_interval(model, optimizer, data, games, updates - INTERVAL_UPDATES,
                                               attempt, report, device)
        metrics = {}
        for field, key in (("training_monitor", "train_monitor"), ("validation", "epoch_validation")):
            _progress(attempt, report, field)
            metrics[field] = evaluate_epoch(model, diagnostics[key], batch_size=BATCH, device=device)
        if any(not tensor.isfinite().all() for tensor in model.state_dict().values()):
            raise ValueError("A nonfinite model cannot be committed")
        lifetime = start_step + updates
        checkpoint = save_checkpoint(output / "checkpoints", model, optimizer, step=lifetime,
            config_sha256=config_ref["sha256"], provenance_sha256=provenance_ref["sha256"],
            progress={"schema": VERSION, "interval": interval, "sampler_step": updates,
                      "lifetime_updates": lifetime, "lifetime_examples": initial_examples + updates * BATCH})
        row = {"schema": VERSION, "interval": interval, "updates": updates, "lifetime_updates": lifetime,
               "learning_rate_used": rate, "batch_size": BATCH, "online_training": online, **metrics,
               "new_game_exposure": exposure, "checkpoint": checkpoint, "config": config_ref,
               "provenance": provenance_ref, "original_metrics": records[interval]["metrics"],
               "previous_interval": chain[-1] if chain else None}
        chain.append(_record(output / f"interval-{interval:02d}.json", row))
        report["last_committed_interval"] = chain[-1]
        _progress(attempt, report, "interval committed")
    if source != _source():
        raise ValueError("Training source changed during execution")
    last = read(chain[-1])
    return {"schema": VERSION, "status": "completed", "interval": INTERVALS,
            "selection": config["parameters"]["selection"], "updates": last["updates"],
            "lifetime_updates": last["lifetime_updates"], "checkpoint": last["checkpoint"], "config": config_ref,
            "provenance": provenance_ref, "normalizer": config["inputs"]["normalizer"], "additions": additions_ref,
            **({"initialization": "seeded_random"} if scratch else {"original_interval_0": _checkpoint_ref(start)}),
            "original_interval_12": _checkpoint_ref(records[-1]["checkpoint"]), "intervals": chain}


def run(directory, additions_sha256, *, resume_interval_sha256=None, scratch=False):
    root = Path(directory).resolve()
    if scratch != (root.name == SCRATCH.name):
        raise ValueError("Scratch training requires its own study directory and --from-scratch")
    additions_ref = {"path": str(root / "data" / "additions.json"), "sha256": additions_sha256}
    games = _new_games(read(additions_ref))
    output = root / "training"
    if resume_interval_sha256 is None:
        output.mkdir()
    if output.is_symlink() or not output.is_dir():
        raise ValueError("Training output must be a real directory inside the run")
    with (output / ".worker.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "selected.json").exists() or (output / "resources.json").exists():
            raise FileExistsError("This run already published terminal training artifacts")
        attempts = output / "attempts"
        attempts.mkdir(exist_ok=True)
        prior = sorted(attempts.iterdir())
        chain = _chain(output, resume_interval_sha256, 0 if scratch else START_STEP)
        if chain and (not prior or any(not (p / "outcome.json").is_file() for p in prior)):
            raise ValueError("An earlier worker lacks its final resource record; explicit recovery needs its costs")
        attempt = attempts / f"{len(prior) + 1:03d}"
        attempt.mkdir()
        report = {"attempt": attempt.name, "resume_interval_sha256": resume_interval_sha256, "attempted_step": 0,
                  "completed_step": 0, "last_committed_interval": None, "start_monotonic": time.monotonic(),
                  "start_cpu": time.process_time(), "launch_utc": datetime.now(timezone.utc).isoformat()}
        _progress(attempt, report, "preparing")
        try:
            result = _execute(output, attempt, report, additions_ref, games, chain, scratch=scratch)
        except BaseException as error:
            report.update(error_type=type(error).__name__, reason=str(error))
            failure = _progress(attempt, report, "failed")
            save_json(attempt / "outcome.json", failure)
            raise
        save_json(attempt / "outcome.json", _progress(attempt, report, "completed"))
        result["resources"] = _record(output / "resources.json", _resources(attempts))
        save_json(output / "selected.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--additions-sha256", required=True)
    parser.add_argument("--resume-interval-sha256", help="explicit hash of the latest committed interval")
    parser.add_argument("--from-scratch", action="store_true")
    args = parser.parse_args()

    def stop(signum, frame):
        raise InterruptedError("Training worker received a termination request")

    signal.signal(signal.SIGTERM, stop)
    result = run(args.run_directory, args.additions_sha256, resume_interval_sha256=args.resume_interval_sha256,
                 scratch=args.from_scratch)
    print(f"Selected interval {result['interval']} after {result['updates']} updates", flush=True)


if __name__ == "__main__":
    main()
