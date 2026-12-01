"""One target-rank-only checkpoint and bounded Human SL game sample."""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from kenggo.baseline_training import _source_identity
from kenggo.checkpoints import read_json, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.history_recipe import DEFAULTS, RECIPE
from kenggo.history16_study import choose_sample
from kenggo.history_study import ROUND_UPDATES, select_committed
from kenggo.progressive_training import ROOT, Study, StopStudy, dataset_inputs, pin, require_completed
from kenggo.resource_ledger import BudgetLedger
from kenggo.tracking import validate_config


VERSION = "e2_own_rank_study_v1"
BUDGET_ID = "e2-own-rank-owner-followup-20261201-v1"
OUTPUT = "runs/e2-own-rank-2026-12-01"
STAGE_ID = "own-rank-20261201"
RANKS = ("12k", "9k", "6k", "3k", "1k")
LIMITS = {"wall_seconds": 259200, "cpu_seconds": 777600, "gpu_seconds": 57600,
          "output_bytes": 48 * 1024**3, "publication_seconds": 14400}
MAX_INTERVALS = 24
TRAINING_SECONDS = 86400
UNIT = "kenggo-e2-own-rank-20261201.service"


def validate_plan(plan):
    validate_config(plan)
    params, refs = plan["parameters"], plan["inputs"]
    if (plan["purpose"] != "own-rank-study" or plan["budget_id"] != BUDGET_ID
            or plan["seed"] != 20261129 or plan["arm"] != "target-rank-16"
            or params["limits"] != LIMITS or params["output"] != OUTPUT
            or params["stage_id"] != STAGE_ID or params["recipe"] != RECIPE
            or params["round_updates"] != ROUND_UPDATES or params["training_rows"] != 3999997
            or params["max_intervals"] != MAX_INTERVALS or params["ranks"] != list(RANKS)
            or params["model"] != {"blocks": 8, "channels": 128, "rank_conditioned": True,
                                    "history_input": 64, "history": 16, "target_rank_only": True}
            or params["sample_choices"] != [100, 50, 25, 20]
            or params["probe_pairs"] != 1 or params["cost_factor"] != 1.5):
        raise ValueError("The history-16 follow-up requires its frozen recipe, sample and allowance")
    for ref in [*refs.values(), *params["base_inputs"].values()]:
        if reference(path(ref))["sha256"] != ref["sha256"]:
            raise ValueError("A follow-up input differs from its pin")
    allowance = read(refs["allowance"])
    if (allowance["schema"] != "e2_own_rank_allowance_v1"
            or allowance["budget_id"] != BUDGET_ID or allowance["limits"] != LIMITS
            or allowance["prior_resources"] != refs["prior_resources"]
            or datetime.fromisoformat(allowance["deadline_utc"])
            - datetime.fromisoformat(allowance["launch_utc"]) != timedelta(seconds=LIMITS["wall_seconds"])):
        raise ValueError("The follow-up cannot replace or extend its original allowance")
    prior = read(refs["prior_resources"])
    if prior["reservations"] or prior["budget_breached"]:
        raise ValueError("The earlier study must be settled before this follow-up")
    parent = read(refs["parent_config"])
    if parent["parameters"]["model"] != {k: params["model"][k] for k in
                                           ("blocks", "channels", "rank_conditioned")}:
        raise ValueError("Keep the common parent architecture")
    return allowance


class OwnRankStudy(Study):
    version = VERSION
    limit_description = "three-day own-rank"
    job_module = "kenggo.own_rank_jobs"
    final_reserve = {"cpu_seconds": 30000, "gpu_seconds": 3600, "output_bytes": 4 * 1024**3}

    def __init__(self, plan, plan_ref, output):
        allowance = validate_plan(plan)
        self.plan, self.output = plan, Path(output).resolve()
        if self.output != (ROOT / OUTPUT).resolve() or (self.output / "session.json").exists():
            raise FileExistsError("Use the one prepared output; a launched follow-up cannot restart")
        self.limits = LIMITS.copy()
        self.launch = datetime.fromisoformat(allowance["launch_utc"])
        self.deadline = datetime.fromisoformat(allowance["deadline_utc"])
        if self.launch.tzinfo is None or self.deadline.tzinfo is None:
            raise ValueError("The allowance needs absolute timezone-aware timestamps")
        self.production_end = self.deadline - timedelta(seconds=LIMITS["publication_seconds"])
        self.training_end = self.launch + timedelta(seconds=TRAINING_SECONDS)
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.started = (allowance["monotonic_launch"] if boot == allowance["boot_id"] else
                        time.monotonic() - (datetime.now(timezone.utc) - self.launch).total_seconds())
        self.cpu_started, self.accounted_cpu, self.closed = time.process_time(), 0.0, False
        self.ledger = BudgetLedger.open(self.output / "resources.json", budget_id=BUDGET_ID,
                                        gpu_seconds=LIMITS["gpu_seconds"])
        snapshot = self.ledger.snapshot()
        if snapshot["state"]["reservations"] or snapshot["budget_breached"]:
            raise ValueError("All setup jobs must settle before the sole production launch")
        refs = plan["inputs"]
        self.state = {"schema": VERSION, "status": "running", "plan": plan_ref,
            "launch_utc": self.launch.isoformat(), "deadline_utc": self.deadline.isoformat(),
            "training_deadline_utc": self.training_end.isoformat(), "limits": LIMITS,
            "finalization_reserve": self.final_reserve, "stages": {}, "reason": None,
            "prior_costs": refs["prior_resources"], "promotion": False,
            "preparation": refs["preparation"], "assessments": {},
            "parent_checkpoint": {**refs["parent_checkpoint"], "config": refs["parent_config"],
                                  "provenance": refs["parent_provenance"]},
            "trials": [{"id": "target-rank-16", "parameters": {"history": 16, "target_rank_only": True},
                        "training": [], "status": "pending"}],
            "controller_identity": {"pid": os.getpid(), "boot_id": boot,
                "startticks": int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
                "monotonic_launch": self.started}, "service_unit": UNIT,
            "source": _source_identity(), "value_metrics": "diagnostic only"}
        self.require(600, 600, 1024**3)
        save_json(self.output / "session.json", {key: self.state[key] for key in
            ("schema", "plan", "launch_utc", "deadline_utc", "training_deadline_utc", "limits",
             "prior_costs", "controller_identity", "service_unit", "source")})
        self.ledger.reserve(self.supervisor_id, estimate_gpu_seconds=0, shutdown_gpu_seconds=0,
                            metadata={"purpose": "own_rank_supervisor", "cpu_reserve": 60})
        self.persist()

    def config(self, *, purpose, arm, inputs, parameters):
        base = self.plan["parameters"]["base_inputs"]
        required = {key: base[key] for key in ("data", "split", "rules")}
        return super().config(purpose=purpose, arm=arm, inputs=required | inputs, parameters=parameters)

    def stage(self, name, config, **kwargs):
        try:
            return super().stage(name, config, **kwargs)
        finally:
            if config["purpose"] == "human-rank-batch":
                supplements = []
                for rank in RANKS:
                    summary = self.output / name / "worker" / rank / "summary.json"
                    if summary.is_file():
                        result = json.loads(summary.read_text())
                        supplement = result["costs"]["conservative_cpu_supplement"]
                        if type(supplement) not in (int, float) or not math.isfinite(supplement) or supplement < 0:
                            raise ValueError("Invalid conservative match CPU supplement")
                        supplements.append(supplement)
                charge = sum(supplements)
                if charge:
                    identity = name + "-conservative-cpu"
                    self.ledger.reserve(identity, estimate_gpu_seconds=0, shutdown_gpu_seconds=0,
                        metadata={"purpose": "retain inner match forced-shutdown CPU bounds"})
                    self.ledger.record(identity, allocations=[], outcome="completed",
                        arm_shares={"target-rank-16": 1}, cpu_seconds=charge, wall_seconds=0)
                    self.persist()


def train(study, preparation):
    params, refs = study.plan["parameters"], study.plan["inputs"]
    fitting = dataset_inputs(refs["fitting_summary"], params["base_inputs"])
    fitting["history_training"] = preparation["history_training"]
    if read(fitting["examples"])["counts"]["train"]["examples"] != params["training_rows"]:
        raise ValueError("The fitting row count changed")
    trial, parent = study.state["trials"][0], study.state["parent_checkpoint"]
    original_parent_step = read(pin(parent))["step"]
    for epoch in range(MAX_INTERVALS + 1):
        wall = 1800 if epoch == 0 else 3600
        remaining_training = min((study.training_end - datetime.now(timezone.utc)).total_seconds(),
                                 TRAINING_SECONDS - time.monotonic() + study.started)
        if remaining_training < wall + 240:
            trial.update(status="stopped", stop_reason="training_time_reserve")
            break
        try:
            study.require(wall + 240, wall * 1.2 + 240, 1024**3, gpu=wall + 10)
        except StopStudy:
            trial.update(status="stopped", stop_reason="shared_budget")
            break
        inputs = {**fitting, "parent_checkpoint": pin(parent), "parent_config": parent["config"],
                  "parent_provenance": parent["provenance"],
                  "train_monitor": preparation["train_monitor"],
                  "epoch_validation": preparation["epoch_validation"]}
        config = study.config(purpose="continuation-training", arm="target-rank-16", inputs=inputs,
            parameters={"recipe": RECIPE, "stage_id": STAGE_ID, "round_updates": ROUND_UPDATES,
                "model": params["model"], "training_rows": params["training_rows"], "device": "cuda",
                "checkpoint_reserve_seconds": 300, "evaluate_only": epoch == 0, "target_round": epoch,
                "inference_contract": "komi_comparison_v1", "training_komi_halfpoints": [1, 13], **DEFAULTS})
        stage, summary = study.stage(f"target-rank-16-epoch{epoch:02d}", config,
                                      wall=wall, output_bytes=1024**3, gpu=True)
        trial["training"].append({"epoch": epoch, "stage": stage})
        require_completed(stage)
        parent = summary["latest_checkpoint"]
        trial.update(status="training", selected=summary["best_checkpoint"],
                     completed_rounds=summary["progress"]["completed_rounds"])
        if summary["patience_exhausted"] or epoch == MAX_INTERVALS:
            trial.update(status="stopped", stop_reason="validation_plateau" if summary["patience_exhausted"]
                         else "maximum_intervals")
            break
        study.persist()
    select_committed(trial, preparation["epoch_validation"], original_parent_step, stage_id=STAGE_ID)
    if not trial.get("selected"):
        raise StopStudy("No committed history-16 checkpoint is available")
    selected_config = read(trial["selected"]["config"])
    if selected_config["parameters"]["model"] != params["model"]:
        raise ValueError("Selected checkpoint must retain the frozen target-rank-only model")
    trial["selected_new_updates"] = trial["selected"]["step"] - original_parent_step
    admitted = trial["selected_new_updates"] >= ROUND_UPDATES
    reason = ("Selected checkpoint has a completed training interval" if admitted else
              "Initial checkpoint selected; assessment and games are not admitted")
    study.state.update(selected_trial_id="target-rank-16", selection="minimum stopping-validation NLL")
    selection = study.output / "selection.json"
    save_json(selection, {"method": study.state["selection"], "trial": trial,
                          "assessment_games_admitted": admitted, "admission_reason": reason,
                          "assessment_seen": False, "games_seen": False})
    study.state["selection_record"] = reference(selection)
    study.persist()
    if not admitted:
        raise StopStudy(reason)


def match_requests(study, *, phase, pairs, budgets):
    params, refs = study.plan["parameters"], study.plan["inputs"]
    checkpoint = study.state["trials"][0]["selected"]
    training = read(checkpoint["config"])
    inputs = training["inputs"]
    artifacts = {"checkpoint_manifest": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"],
        "config_path": checkpoint["config"]["path"], "config_sha256": checkpoint["config"]["sha256"],
        "provenance_sha256": checkpoint["provenance"]["sha256"],
        "normalizer_path": inputs["normalizer"]["path"], "normalizer_sha256": inputs["normalizer"]["sha256"],
        "examples_sha256": inputs["examples"]["sha256"], "model_config": params["model"]}
    return [{"schema": "human_rank_matches_v1", "phase": phase, "rank": rank, "pairs": pairs,
             "seed": (2026120100 if phase == "probe" else 2026120200) + index,
             "bootstrap_seed": 2026120300 + index, "source_revision": study.state["source"]["commit"],
             "learned_artifacts": artifacts,
             **{key: refs[key] for key in ("human_profile", "referee_profile")},
             **params["match_template"], "runner_budget": budgets[rank]}
            for index, rank in enumerate(RANKS)]


def games(study):
    budgets = {rank: {"wall_seconds": 7500, "cpu_seconds": 9000, "output_bytes": 256 * 1024**2}
               for rank in RANKS}
    refs = study.plan["inputs"]
    common = {key: refs[key] for key in refs if key.startswith(("human_", "referee_"))}
    for phase in ("probe", "sample"):
        if phase == "probe":
            pairs, wall, cpu = 1, 8100, 46800
        else:
            costs = study.costs()
            remaining_wall = min((study.production_end - datetime.now(timezone.utc)).total_seconds(),
                LIMITS["wall_seconds"] - costs["elapsed_seconds"] - LIMITS["publication_seconds"])
            remaining_cpu = LIMITS["cpu_seconds"] - costs["cpu_seconds"] - study.final_reserve["cpu_seconds"]
            decision = choose_sample(probe, remaining_wall=remaining_wall, remaining_cpu=remaining_cpu)
            save_json(study.output / "sample-decision.json", decision)
            study.state["sample_decision"] = reference(study.output / "sample-decision.json")
            pairs, budgets = decision["pairs_per_rank"], decision["budgets"]
            wall, cpu = decision["wall_seconds"], decision["cpu_seconds"]
        requests = match_requests(study, phase=phase, pairs=pairs, budgets=budgets)
        request_path = study.output / f"{phase}-requests.json"
        save_json(request_path, requests)
        stage, result = study.stage("games-" + phase, study.config(purpose="human-rank-batch",
            arm="target-rank-16", inputs={**common, "requests": reference(request_path)}, parameters={}),
            wall=wall, cpu=cpu, output_bytes=12 * 1024**3)
        study.state["games_" + phase] = stage["summary"]
        study.persist()
        require_completed(stage)
        probe = {rank: read(ref) for rank, ref in result["ranks"].items()}


def execute(study):
    base = study.plan["parameters"]["base_inputs"]
    stage, _ = study.stage("readiness", study.config(purpose="own-rank-readiness", arm="shared",
        inputs=base, parameters={}), wall=600, cpu=600, output_bytes=256 * 1024**2, gpu=True)
    require_completed(stage)
    preparation = read(study.state["preparation"])
    train(study, preparation)
    checkpoint = study.state["trials"][0]["selected"]
    stage, _ = study.stage("assessment-target-rank-16", study.config(purpose="history-assessment", arm="target-rank-16",
        inputs={**base, "checkpoint": pin(checkpoint), "training_config": checkpoint["config"],
                "training_provenance": checkpoint["provenance"],
                **{"assessment_" + key: ref for key, ref in preparation["assessments"].items()}},
        parameters={"device": "cuda"}), wall=1800, cpu=1800, output_bytes=1024**3, gpu=True)
    require_completed(stage)
    study.state["assessments"]["target-rank-16"] = stage["summary"]
    study.persist()
    games(study)


def run(plan_path, plan_pin, output):
    source = _source_identity()
    if source["patch_sha256"] != sha256(b"").hexdigest():
        raise ValueError("Commit the independently reviewed follow-up before production")
    plan = read_json(plan_path, plan_pin)
    study = OwnRankStudy(plan, reference(plan_path), output)
    status, reason = "failed", "Controller did not finish"
    try:
        execute(study)
        status, reason = "completed", "Training, selected development assessment and frozen game sample finished"
    except Exception as error:
        reason = type(error).__name__ + ": " + str(error)
    finally:
        result = study.finish(status, reason)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("output")
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    result = run(args.plan, args.plan_sha256, args.output)
    print(json.dumps({key: result[key] for key in ("status", "reason", "deadline_utc")}))
    raise SystemExit(0 if result["status"] == "completed" else 1)


if __name__ == "__main__":
    main()
