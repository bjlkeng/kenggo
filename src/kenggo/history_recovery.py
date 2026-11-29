"""One reviewed recovery of the initial history evaluation's module-identity failure."""

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import time

from kenggo import history_study
from kenggo.baseline_training import _source_identity
from kenggo.checkpoints import file_hash, read_json, save_json
from kenggo.continuation_data import reference
from kenggo.pilot_jobs import _output_bytes
from kenggo.policy_recovery import stopped_unit
from kenggo.resource_ledger import BudgetLedger


ROOT = Path(__file__).resolve().parents[2]
VERSION = "e3_history_recovery_v1"
ORIGINAL = "runs/e3-history-2026-11-29"
OUTPUT = "runs/e3-history-recovery-2026-11-29"
ORIGINAL_UNIT = "kenggo-e3-history-20261129.service"
UNIT = "kenggo-e3-history-recovery-20261129.service"
LAUNCH = "2026-11-29T02:45:26.023657+00:00"
DEADLINE = "2026-12-02T02:45:26.023657+00:00"
PLAN_SHA256 = "916861c3cbddf0316485e09f4e67877eead89a447ef86d8ae5ade95f69d662b9"
ERROR = "Epoch evaluation requires a pinned diagnostic and positive batch size"
PREFIX = "recovery1-"
EMPTY_PATCH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def read(ref):
    if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
        raise ValueError("Recovery evidence requires a path and SHA-256")
    return read_json((ROOT / ref["path"]).resolve(), ref["sha256"])


def validate_evidence(plan, session, summary, progress, before, current):
    common = ("schema", "plan", "launch_utc", "deadline_utc", "limits", "finalization_reserve",
              "prior_costs", "controller_identity", "source")
    if (summary != progress or any(session[key] != summary[key] for key in common)
            or session["schema"] != history_study.VERSION or session["launch_utc"] != LAUNCH
            or session["deadline_utc"] != DEADLINE or session["plan"]["sha256"] != PLAN_SHA256
            or session["limits"] != history_study.LIMITS
            or session["finalization_reserve"] != history_study.HistoryStudy.final_reserve
            or session["prior_costs"] != plan["inputs"]["prior_resources"]
            or summary["status"] != "budget_or_evidence_stop" or summary["active_stage"] is not None
            or summary["reason"] != "Every declared trial needs a complete validation checkpoint"
            or summary["assessments"] or summary["promotion"] is not False
            or any(key in summary for key in ("recovery", "selection_record", "selected_trial_id", "comparison"))
            or set(summary["stages"]) != {"readiness", "preparation", "publication"}):
        raise ValueError("Recovery requires the unchanged initial history evaluation failure")
    trials = summary["trials"]
    if (len(trials) != 4 or any(trial["id"] != spec["id"]
            or trial["parameters"] != {"history": spec["history"]}
            for trial, spec in zip(trials, history_study.TRIALS))
            or trials[0]["status"] != "failed" or len(trials[0]["training"]) != 1
            or trials[0]["training"][0]["epoch"] != 0
            or any(trial["training"] or trial["status"] != "stopped" for trial in trials[1:])
            or len(summary["failed_attempts"]) != 1
            or summary["failed_attempts"][0]["name"] != "history-0-epoch00"):
        raise ValueError("Recovery cannot discard trained or measured trial state")
    failed = trials[0]["training"][0]["stage"]
    worker = read(failed["summary"])
    job = read(failed["artifacts"]["worker/job.json"])
    if (worker["status"] != "failed" or worker["error_type"] != "ValueError" or worker["reason"] != ERROR
            or any(worker[key] != 0 for key in ("completed_updates", "attempted_updates", "uncertain_updates"))
            or worker["commits"] or worker["progress"]["sampler_step"] != 0
            or worker["progress"]["completed_rounds"] != 0
            or job["status"] != "failed" or job["exit_code"] != 1):
        raise ValueError("Only the known failure before any updates or measurements can recover")
    for name in ("readiness", "preparation", "publication"):
        stage = summary["stages"][name]
        if (stage["status"] != "completed" or stage["job"]["status"] != "completed"
                or stage["job"]["exit_code"] != 0 or read(stage["summary"])["status"] != "completed"):
            raise ValueError("Retained preparation, readiness and failure publication must be complete")
        for key in ("config", "provenance"):
            read(stage[key])
    if summary["preparation"] != summary["stages"]["preparation"]["summary"]:
        raise ValueError("Recovery preparation differs from the completed stage")
    saved = summary["costs"]["ledger"]["state"]
    for older, newer in ((saved, before), (before, current)):
        entries = older["entries"]
        if (older["reservations"] or older["budget_breached"] or newer["reservations"]
                or newer["budget_breached"] or newer["budget_id"] != plan["budget_id"]
                or newer["gpu_seconds"] != history_study.LIMITS["gpu_seconds"]
                or newer["entries"][:len(entries)] != entries
                or any(not entry["run_id"].startswith("auxiliary-") or entry["allocations"]
                       for entry in newer["entries"][len(entries):])
                or any(entry["run_id"].startswith(PREFIX) for entry in newer["entries"])):
            raise ValueError("Recovery must retain all charges; only settled CPU verification may follow the snapshot")


def admit(request_path, request_pin):
    request = read_json(request_path, request_pin)
    required = {"schema", "plan", "session", "summary", "progress", "ledger_before", "service_before",
                "source_files"}
    original, output = ROOT / ORIGINAL, ROOT / OUTPUT
    if (set(request) != required or request["schema"] != VERSION or os.path.lexists(output)
            or original.is_symlink() or not original.is_dir()):
        raise ValueError("Unknown or already used history recovery request")
    for key, expected in (("plan", ROOT / "configs/e3_history_v1.json"),
                          *((key, original / (key + ".json")) for key in ("session", "summary", "progress"))):
        if (ROOT / request[key]["path"]).resolve() != expected.resolve():
            raise ValueError("Recovery evidence changed its fixed path")
    plan, session, summary, progress, before, anchor = (read(request[key]) for key in
        ("plan", "session", "summary", "progress", "ledger_before", "service_before"))
    if request["plan"] != session["plan"]:
        raise ValueError("Recovery changed the original plan")
    history_study.validate_plan(plan)
    source = _source_identity()
    if source["patch_sha256"] != EMPTY_PATCH or not request["source_files"]:
        raise ValueError("Recovery requires clean reviewed source")
    for ref in request["source_files"]:
        if file_hash(ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError("Reviewed recovery source changed")
    ledger = BudgetLedger.open(original / "resources.json", budget_id=plan["budget_id"],
                               gpu_seconds=history_study.LIMITS["gpu_seconds"])
    snapshot = ledger.snapshot()
    validate_evidence(plan, session, summary, progress, before, snapshot["state"])
    unit = stopped_unit(ORIGINAL_UNIT, output=ORIGINAL, modules={"kenggo.history_study",
        "kenggo.history_jobs", "kenggo.continuation_training", "kenggo.history_runtime"})
    if unit != anchor:
        raise ValueError("The original service identity changed since review")
    identity = session["controller_identity"]
    service_started = int(unit["ExecMainStartTimestampMonotonic"]) / 1_000_000
    if (Path("/proc/sys/kernel/random/boot_id").read_text().strip() != identity["boot_id"]
            or unit["ExecMainPID"] != str(identity["pid"])
            or not service_started <= identity["monotonic_launch"] <= service_started + 30):
        raise ValueError("The original monotonic clock anchor changed")
    launch, deadline = datetime.fromisoformat(LAUNCH), datetime.fromisoformat(DEADLINE)
    elapsed = max(summary["costs"]["elapsed_seconds"], time.monotonic() - identity["monotonic_launch"],
                  (datetime.now(timezone.utc) - launch).total_seconds())
    if elapsed >= history_study.LIMITS["wall_seconds"] - history_study.LIMITS["publication_seconds"]:
        raise ValueError("The original training allowance has expired")
    if _output_bytes(original) >= history_study.LIMITS["output_bytes"]:
        raise ValueError("The original output allowance is exhausted")
    return {"request": request, "request_ref": reference(request_path), "plan": plan, "session": session,
            "summary": summary, "ledger": ledger, "snapshot": snapshot, "original": original, "output": output,
            "launch": launch, "deadline": deadline, "elapsed": elapsed, "source": source}


class Recovery(history_study.HistoryStudy):
    supervisor_id = PREFIX + "supervisor"
    run_prefix = PREFIX

    def __init__(self, request_path, request_pin):
        self.cpu_started = time.process_time()
        checked = admit(request_path, request_pin)
        self.plan, self.output, self.original_output = checked["plan"], checked["output"], checked["original"]
        self.launch, self.deadline, self.ledger = checked["launch"], checked["deadline"], checked["ledger"]
        self.limits = deepcopy(checked["session"]["limits"])
        self.production_end = self.deadline - timedelta(seconds=self.limits["publication_seconds"])
        self.started = time.monotonic() - checked["elapsed"]
        self.accounted_cpu, self.closed = 0.0, False
        self.state = deepcopy(checked["summary"])
        evidence = {"schema": VERSION, "request": checked["request_ref"],
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "original_trials": self.state["trials"], "original_publication": self.state["stages"]["publication"],
            "original_session": checked["request"]["session"],
            "accounting": "Original deadline, ledger and failed attempt retained; readiness and preparation reused."}
        self.state.update(status="running", reason=None, active_stage=None, recovery=evidence,
            source=checked["source"], stages={key: self.state["stages"][key] for key in ("readiness", "preparation")},
            trials=[{"id": spec["id"], "parameters": {"history": spec["history"]},
                     "training": [], "status": "pending"} for spec in history_study.TRIALS])
        for key in ("review", "review_input"):
            self.state.pop(key, None)
        self.state["controller_identity"] = {"pid": os.getpid(),
            "startticks": int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
            "boot_id": checked["session"]["controller_identity"]["boot_id"], "monotonic_launch": self.started}
        self.output.mkdir(parents=True, exist_ok=False)
        if self.ledger.snapshot() != checked["snapshot"]:
            raise ValueError("The ledger changed during recovery admission")
        self.ledger.reserve(self.supervisor_id, estimate_gpu_seconds=0, shutdown_gpu_seconds=0,
            metadata={"purpose": "history_recovery_supervisor", "cpu_reserve": 60, "request_sha256": request_pin})
        save_json(self.output / "session.json", {**checked["session"], "recovery": evidence,
            "source": checked["source"], "controller_identity": self.state["controller_identity"],
            "service_unit": UNIT, "ledger_path": str(self.ledger.path)})
        self.persist()

    def costs(self):
        costs = super().costs()
        costs["elapsed_seconds"] = max(costs["elapsed_seconds"],
                                       (datetime.now(timezone.utc) - self.launch).total_seconds())
        costs["output_bytes"] += _output_bytes(self.original_output)
        return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = history_study.run_study(Recovery(args.request, args.sha256))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
