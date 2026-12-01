"""Bounded preparation, assessment and publication for history inputs."""

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
import time

from kenggo.baseline_training import _source_identity
from kenggo.checkpoints import json_hash, read_json, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.history_recipe import TRIALS
from kenggo.progressive_evaluation import assess, paired_losses
from kenggo.progressive_jobs import readiness as cuda_readiness
from kenggo.tracking import validate_config


def history_probe(device, *, window=64, target_rank_only=False):
    import torch
    from kenggo.checkpoints import seed_all
    from kenggo.encoding import Context, encode
    from kenggo.go import Game, PASS
    from kenggo.learner import ModelConfig, PopulationModel, model_inputs
    seed_all(20261129)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    game = Game.new()
    for action in (0, PASS, 20):
        game = game.play(game.position.to_play, action)
    raw = encode(game, Context("9k", "9k") if target_rank_only else Context(), history=64)
    inputs = {name: torch.from_numpy(value.copy()).unsqueeze(0).to(device) for name, value in raw.items()}
    model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=window,
                                       target_rank_only=target_rank_only)).to(device)
    logits, _ = model(model_inputs(inputs, model.config))
    torch.nn.functional.cross_entropy(logits, torch.tensor([PASS], device=device)).backward()
    if device == "cuda":
        torch.cuda.synchronize()
    for name in ("history_stem", "history_metadata"):
        grad = getattr(model, name).weight.grad
        if grad is None or not torch.isfinite(grad).all() or not torch.count_nonzero(grad):
            raise ValueError("History features did not receive finite nonzero policy gradients")
    if target_rank_only:
        grad = model.rank_embedding.weight.grad
        if grad is None or not torch.isfinite(grad).all() or not torch.count_nonzero(grad):
            raise ValueError("Target rank did not receive finite nonzero policy gradients")
    return f"deterministic synthetic history{window} target_rank_only={target_rank_only} forward/backward; no fitting data"


def readiness():
    result = cuda_readiness()
    result["history_check"] = history_probe("cuda")
    return result


def compare(inputs, *, check_budget=lambda: None):
    selection = read(inputs["selection"])
    identities = [trial["id"] for trial in TRIALS]
    if selection["selected_trial_id"] not in identities or selection["assessment_seen"] is not False:
        raise ValueError("Trial selection must be sealed before assessment")
    assessments = {name: read(inputs[name]) for name in ["parent", *identities]}
    selected = {trial["id"]: trial["selected"] for trial in selection["trials"]}
    if len(selection["trials"]) != len(identities) or set(selected) != set(identities) or any(
            assessments[identity]["status"] != "completed"
            or assessments[identity]["checkpoint"] != {key: selected[identity][key]
                for key in ("path", "sha256", "config", "provenance")}
            for identity in identities):
        raise ValueError("Assessment checkpoints differ from the sealed validation selection")
    reports = {name: report["reports"] for name, report in assessments.items()}
    scopes = {role + "_komi" + str(komi) for role in
              ("population_development", "validation_development") for komi in (1, 13)}
    if assessments["parent"]["status"] != "completed" or any(set(refs) != scopes for refs in reports.values()):
        raise ValueError("Every trial must use the same complete fixed assessment")
    comparisons = {}
    for identity in identities:
        comparisons[identity] = {}
        for label, opponent in (("against_parent", "parent"), ("against_baseline", identities[0])):
            comparisons[identity][label] = {}
            for scope, ref in reports[identity].items():
                check_budget()
                comparisons[identity][label][scope] = paired_losses(read(ref), read(reports[opponent][scope]))
    return {"schema": "e3_history_comparison_v1", "status": "completed",
        "selected_trial_id": selection["selected_trial_id"], "baseline_trial_id": identities[0], "matched_round": selection.get("round"),
        "comparisons": comparisons,
        "notes": ["Selection used stopping validation, before these assessment predictions existed.",
                  "Single-seed exploratory continuations; selected checkpoints may differ in training amount.",
                  "The separate matched comparison uses the largest completed interval shared by all arms.",
                  "Value error is diagnostic only and never vetoes a policy result.",
                  "Final and confirmation targets remain closed; no playing strength is established."]}


PRIMARY = "validation_development_komi13"
CRITERIA = {"primary_scope": PRIMARY, "minimum_agreement_gain": 0.005,
    "agreement_interval_lower_exceeds": 0, "maximum_nll_point_change": 0,
    "maximum_nll_interval_upper": 0.02, "other_scope_nll_regression": 0.02,
    "other_scope_agreement_regression": -0.005,
    "required_comparisons": ["selected", "matched"],
    "scope": "one seed, three exploratory screens; not a promotion or confirmatory test"}


def _supported(metric):
    value = metric.get("estimate", {}).get("value")
    uncertainty = metric.get("uncertainty", {})
    interval = uncertainty.get("interval95")
    if (metric.get("status") != "available" or uncertainty.get("status") != "available"
            or type(value) not in (int, float) or not math.isfinite(value)
            or not isinstance(interval, list) or len(interval) != 2
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in interval)):
        return None
    return value, interval


def directions(selected, matched):
    """Describe preset screens without changing the validation-selected checkpoint."""
    result = {}
    for trial in TRIALS[1:]:
        identity = trial["id"]
        passed, reasons = True, []
        for label, comparison in (("selected", selected), ("matched", matched)):
            scopes = comparison["comparisons"][identity]["against_baseline"]
            primary = scopes[PRIMARY]["metrics"]
            agreement, nll = _supported(primary["top1"]), _supported(primary["nll"])
            useful = (agreement is not None and nll is not None
                and agreement[0] >= 0.005 and agreement[1][0] > 0
                and nll[0] <= 0 and nll[1][1] <= 0.02)
            if not useful:
                passed = False
                reasons.append(label + ": primary agreement/NLL screen not met or unsupported")
            for scope, report in scopes.items():
                error, top1 = _supported(report["metrics"]["nll"]), _supported(report["metrics"]["top1"])
                if (error is not None and error[1][0] > 0.02
                        or top1 is not None and top1[1][1] < -0.005):
                    passed = False
                    reasons.append(label + ": clear prediction regression in " + scope)
        if matched.get("matched_round", 0) == 0:
            passed = False
            reasons.append("No common trained interval; initial evaluation is not new training")
        result[identity] = {"status": "promising_for_confirmation" if passed else "not_established",
                            "reasons": reasons or ["Both selected and equal-update comparisons meet the preset screen"]}
    return {"schema": "e3_history_directions_v1", "status": "completed", "criteria": CRITERIA, "directions": result,
        "selection_unchanged": True, "promotion": False,
        "not_tested": ["stacked historical boards", "history Transformer", "additional training seeds",
                       "playing strength and rank calibration"]}


def run(config_path, config_pin, provenance_path, provenance_pin, output):
    config, provenance = read_json(config_path, config_pin), read_json(provenance_path, provenance_pin)
    validate_config(config)
    if (json_hash(provenance) != provenance_pin or provenance["inputs"] != config["inputs"]
            or provenance["source"] != _source_identity()):
        raise ValueError("History worker configuration and source must match")
    refs = [*config["inputs"].values(), *config["parameters"].get("base_inputs", {}).values()]
    for ref in refs:
        if reference(path(ref))["sha256"] != ref["sha256"]:
            raise ValueError("A history input differs from its pin")
    output = Path(output)
    deadline = datetime.fromisoformat(config["parameters"]["deadline_utc"])
    if deadline.tzinfo is None:
        raise ValueError("The worker deadline requires a timezone")
    monotonic_end = time.monotonic() + (deadline - datetime.now(timezone.utc)).total_seconds()

    def check():
        if min((deadline - datetime.now(timezone.utc)).total_seconds(), monotonic_end - time.monotonic()) < 120:
            raise TimeoutError("The worker deadline was reached")

    check()
    purpose = config["purpose"]
    if purpose == "history-readiness":
        result = readiness()
    elif purpose == "history-preparation":
        from kenggo.history_data import prepare
        from kenggo.progressive_training import dataset_inputs
        fitting = dataset_inputs(config["inputs"]["fitting_summary"], config["parameters"]["base_inputs"])
        result = prepare(config["inputs"]["previous_preparation"], fitting, output, check_budget=check)
    elif purpose == "history-assessment":
        result = assess(config, output, check_budget=check)
    elif purpose == "history-comparison":
        result = compare(config["inputs"], check_budget=check)
    elif purpose == "history-directions":
        result = directions(read(config["inputs"]["selected"]), read(config["inputs"]["matched"]))
    elif purpose == "history-publication":
        from kenggo.policy_review import export
        review_path = output / "review.html"
        export(config["inputs"]["study"], review_path,
               history_path=path(config["inputs"]["review_history"]))
        result = {"status": "completed", "review": reference(review_path),
                  "costs_scope": "Page costs end before publication; final study summary includes publication"}
    else:
        raise ValueError("Unknown history worker purpose")
    check()
    if provenance["source"] != _source_identity():
        raise ValueError("Worker source changed during production")
    save_json(output / "summary.json", result)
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
        run(args.config, args.config_sha256, args.provenance, args.provenance_sha256, args.output)
    except BaseException as error:
        save_json(Path(args.output) / "failure.json", {"status": "failed", "reason": str(error)})
        raise


if __name__ == "__main__":
    main()
