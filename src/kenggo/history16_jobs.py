"""Accounted readiness, assessment and parallel CPU games for history16."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import time

from kenggo.baseline_training import _source_identity
from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.history16_study import RANKS
from kenggo.history_jobs import history_probe
from kenggo.progressive_evaluation import assess
from kenggo.progressive_jobs import readiness
from kenggo.tracking import validate_config


def batch(requests, output, deadline):
    from kenggo.human_rank_matches import prepare_schedule, run_one_rank
    if (not isinstance(requests, list) or [r["rank"] for r in requests] != list(RANKS)
            or len({r["phase"] for r in requests}) != 1
            or len({r["pairs"] for r in requests}) != 1
            or len({r["seed"] for r in requests}) != len(RANKS)):
        raise ValueError("Freeze all five ranks, equal counts and distinct seeds before games")
    output = Path(output)
    frozen = output / "frozen"
    frozen.mkdir(exist_ok=False)
    schedules = {request["rank"]: prepare_schedule(request) for request in requests}
    pins = {}
    for request in requests:
        rank = request["rank"]
        request_path, schedule_path = frozen / f"{rank}-request.json", frozen / f"{rank}-schedule.json"
        save_json(request_path, request)
        save_json(schedule_path, schedules[rank])
        pins[rank] = {"request": reference(request_path), "schedule": reference(schedule_path)}
    save_json(output / "frozen.json", pins)
    results, errors = {}, {}
    with ProcessPoolExecutor(max_workers=len(RANKS), mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_one_rank, request, schedules[request["rank"]],
                               str(output / request["rank"]), deadline): request["rank"] for request in requests}
        for future in as_completed(futures):
            rank = futures[future]
            try:
                result = future.result()
                results[rank] = reference(output / rank / "summary.json")
                if result["status"] != "completed":
                    errors[rank] = result["status"]
            except Exception as error:
                errors[rank] = type(error).__name__ + ": " + str(error)
            save_json(output / "progress.json", {"ranks": results, "errors": errors,
                "pending_ranks": [r for r in RANKS if r not in results and r not in errors]}, replace=True)
    return {"schema": "human_rank_batch_v1", "status": "completed" if not errors else "partial",
            "ranks": results, "errors": errors, "frozen": reference(output / "frozen.json"),
            "scheduled_games": sum(len(s["slots"]) for s in schedules.values()),
            "unreported_ranks": [r for r in RANKS if r not in results],
            "scope": "Every frozen slot remains scheduled, including unreported ranks and killed jobs"}


def run(config_path, config_pin, provenance_path, provenance_pin, output):
    config, provenance = read_json(config_path, config_pin), read_json(provenance_path, provenance_pin)
    validate_config(config)
    if (json_hash(provenance) != provenance_pin or provenance["inputs"] != config["inputs"]
            or provenance["source"] != _source_identity()):
        raise ValueError("Follow-up workers require their pinned source and inputs")
    for ref in config["inputs"].values():
        if reference(path(ref))["sha256"] != ref["sha256"]:
            raise ValueError("A worker input changed")
    deadline = datetime.fromisoformat(config["parameters"]["deadline_utc"])
    if deadline.tzinfo is None:
        raise ValueError("Use an absolute timezone-aware worker deadline")
    monotonic_end = time.monotonic() + (deadline - datetime.now(timezone.utc)).total_seconds()

    def check():
        if min((deadline - datetime.now(timezone.utc)).total_seconds(), monotonic_end-time.monotonic()) < 120:
            raise TimeoutError("Worker finalization reserve reached")

    check()
    purpose = config["purpose"]
    if purpose == "history16-readiness":
        result = readiness()
        result["history_check"] = history_probe("cuda", window=16)
    elif purpose == "history-assessment":
        result = assess(config, Path(output), check_budget=check)
    elif purpose == "human-rank-batch":
        result = batch(read(config["inputs"]["requests"]), output, deadline.isoformat())
    else:
        raise ValueError("Unknown history-16 worker purpose")
    if provenance["source"] != _source_identity():
        raise ValueError("Source changed during the worker")
    check()
    save_json(Path(output) / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("provenance")
    parser.add_argument("output")
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--provenance-sha256", required=True)
    args = parser.parse_args()
    try:
        result = run(args.config, args.config_sha256, args.provenance, args.provenance_sha256, args.output)
    except BaseException as error:
        save_json(Path(args.output) / "failure.json", {"status": "failed", "reason": str(error)})
        raise
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
