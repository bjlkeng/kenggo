"""Accounted readiness, assessment and parallel CPU games for target-rank-only history16."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from kenggo.baseline_training import _source_identity
from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.history16_jobs import batch
from kenggo.history_jobs import history_probe
from kenggo.progressive_evaluation import assess
from kenggo.progressive_jobs import readiness
from kenggo.tracking import validate_config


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
    if purpose == "own-rank-readiness":
        result = readiness()
        result["history_check"] = history_probe("cuda", window=16, target_rank_only=True)
    elif purpose == "history-assessment":
        result = assess(config, Path(output), check_budget=check)
    elif purpose == "human-rank-batch":
        result = batch(read(config["inputs"]["requests"]), output, deadline.isoformat())
    else:
        raise ValueError("Unknown own-rank worker purpose")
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
