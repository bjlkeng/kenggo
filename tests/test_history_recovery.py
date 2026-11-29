"""Recover only the known untrained failure without replacing its allowance."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kenggo import history_recovery as recovery, history_study
from kenggo.checkpoints import save_json
from kenggo.continuation_data import reference
from kenggo.pilot_jobs import _output_bytes
from kenggo.resource_ledger import BudgetLedger


class HistoryRecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(recovery, "ROOT", self.root).start()
        patch.object(recovery.history_study, "validate_plan").start()
        patch.object(recovery, "_source_identity", return_value={"commit": "b" * 40,
            "patch_sha256": recovery.EMPTY_PATCH}).start()
        self.monotonic = 1600.0
        patch.object(recovery.time, "monotonic", side_effect=lambda: self.monotonic).start()
        launch = datetime.now(timezone.utc) - timedelta(minutes=10)
        patch.object(recovery, "LAUNCH", launch.isoformat()).start()
        patch.object(recovery, "DEADLINE", (launch + timedelta(days=3)).isoformat()).start()
        self.original = self.root / recovery.ORIGINAL
        self.original.mkdir(parents=True)
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.plan = {"budget_id": "history-test", "parameters": {"base_inputs": {}},
                     "inputs": {"prior_resources": {"sha256": "a" * 64}}}
        self.plan_ref = self.write("configs/e3_history_v1.json", self.plan)
        patch.object(recovery, "PLAN_SHA256", self.plan_ref["sha256"]).start()
        self.ledger = BudgetLedger.create(self.original / "resources.json", budget_id="history-test",
                                         gpu_seconds=history_study.LIMITS["gpu_seconds"])
        self.charge("original-failure", "failed")
        self.session = {"schema": history_study.VERSION, "plan": self.plan_ref,
            "launch_utc": recovery.LAUNCH, "deadline_utc": recovery.DEADLINE,
            "limits": history_study.LIMITS, "finalization_reserve": history_study.HistoryStudy.final_reserve,
            "prior_costs": self.plan["inputs"]["prior_resources"],
            "source": {"commit": "a" * 40, "patch_sha256": recovery.EMPTY_PATCH},
            "controller_identity": {"pid": 100, "startticks": 999,
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "monotonic_launch": 1000.0}}
        stages = {}
        for name in ("readiness", "preparation", "publication"):
            summary = self.write(f"{recovery.ORIGINAL}/{name}/summary.json", {"status": "completed"})
            stages[name] = {"status": "completed", "summary": summary, "config": summary,
                            "provenance": summary, "job": {"status": "completed", "exit_code": 0}}
        self.worker = {"status": "failed", "reason": recovery.ERROR, "error_type": "ValueError",
            "completed_updates": 0, "attempted_updates": 0, "uncertain_updates": 0, "commits": [],
            "progress": {"sampler_step": 0, "completed_rounds": 0}}
        self.worker_ref = self.write(f"{recovery.ORIGINAL}/history-0-epoch00/worker/training_progress.json", self.worker)
        job = self.write(f"{recovery.ORIGINAL}/history-0-epoch00/worker/job.json",
                         {"status": "failed", "exit_code": 1})
        trials = [{"id": spec["id"], "parameters": {"history": spec["history"]},
                   "status": "stopped", "training": []} for spec in history_study.TRIALS]
        trials[0].update(status="failed", training=[{"epoch": 0, "stage": {
            "summary": self.worker_ref, "artifacts": {"worker/job.json": job}}}])
        self.summary = {**self.session, "status": "budget_or_evidence_stop", "active_stage": None,
            "reason": "Every declared trial needs a complete validation checkpoint", "assessments": {},
            "promotion": False, "trials": trials, "failed_attempts": [{"name": "history-0-epoch00"}],
            "stages": stages, "preparation": stages["preparation"]["summary"],
            "costs": {"ledger": self.ledger.snapshot(), "elapsed_seconds": 500},
            "review": stages["publication"]["summary"], "review_input": stages["publication"]["summary"]}
        self.service = {"ExecMainPID": "100", "ExecMainStartTimestampMonotonic": "999000000",
                        "InvocationID": "c" * 32}
        self.stopped = patch.object(recovery, "stopped_unit", return_value=self.service).start()
        source = self.root / "repair.py"
        source.write_text("# synthetic repaired source\n")
        self.request = {"schema": recovery.VERSION, "plan": self.plan_ref,
            "session": self.write(f"{recovery.ORIGINAL}/session.json", self.session),
            "summary": self.write(f"{recovery.ORIGINAL}/summary.json", self.summary),
            "progress": self.write(f"{recovery.ORIGINAL}/progress.json", self.summary),
            "ledger_before": self.write("evidence/ledger.json", self.ledger.snapshot()["state"]),
            "service_before": self.write("evidence/service.json", self.service), "source_files": [reference(source)]}
        self.request_path = self.root / "evidence/request.json"

    def write(self, name, value):
        destination = self.root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_json(destination, value, replace=True)
        return reference(destination)

    def charge(self, name, outcome="completed"):
        self.ledger.reserve(name, estimate_gpu_seconds=0, shutdown_gpu_seconds=0, metadata={})
        self.ledger.record(name, allocations=[], outcome=outcome, arm_shares={"shared": 1},
            cpu_seconds=7, wall_seconds=1, reason=None if outcome == "completed" else "retained failure")

    def admit(self):
        pin = save_json(self.request_path, self.request, replace=True)
        return recovery.admit(self.request_path, pin)

    def test_recovery_reuses_data_and_ledger_once_and_counts_both_outputs(self):
        self.charge("auxiliary-review", "failed")
        self.admit()
        before = self.ledger.snapshot()["state"]["entries"]
        recovered = recovery.Recovery(self.request_path, reference(self.request_path)["sha256"])
        self.assertEqual(recovered.ledger.path, self.ledger.path)
        self.assertEqual(recovered.launch.isoformat(), recovery.LAUNCH)
        self.assertEqual(recovered.deadline.isoformat(), recovery.DEADLINE)
        self.assertEqual(recovered.state["failed_attempts"], self.summary["failed_attempts"])
        self.assertEqual(recovered.state["recovery"]["original_trials"], self.summary["trials"])
        self.assertEqual(set(recovered.state["stages"]), {"readiness", "preparation"})
        self.assertTrue(all(item["training"] == [] for item in recovered.state["trials"]))
        with patch.object(recovered, "stage", side_effect=AssertionError("unexpected repeated stage")):
            with patch.object(history_study, "train", side_effect=RuntimeError("training boundary")) as train:
                with self.assertRaisesRegex(RuntimeError, "training boundary"):
                    history_study.execute(recovered)
                train.assert_called_once_with(recovered, {"status": "completed"})
        self.assertEqual(recovered.costs()["output_bytes"], _output_bytes(self.original) + _output_bytes(recovered.output))
        self.assertGreaterEqual(recovered.costs()["elapsed_seconds"], 600)
        recovered.finish("failed", "synthetic stop")
        self.assertEqual(self.ledger.snapshot()["state"]["entries"][:-1], before)
        with self.assertRaisesRegex(ValueError, "already used"):
            self.admit()

    def test_prior_charges_cannot_be_replaced_or_new_production_hidden(self):
        self.charge("unreviewed-production")
        with self.assertRaisesRegex(ValueError, "all charges"):
            self.admit()
        self.request["ledger_before"] = self.write("evidence/ledger.json", self.ledger.snapshot()["state"])
        with self.assertRaisesRegex(ValueError, "all charges"):
            self.admit()

    def test_training_attempt_or_measurement_cannot_be_discarded(self):
        for key, value in (("attempted_updates", 1), ("completed_updates", 1), ("uncertain_updates", 1),
                           ("commits", [{"path": "measurement"}]), ("reason", "other failure")):
            with self.subTest(key=key):
                changed = {**self.worker, key: value}
                ref = self.write(self.worker_ref["path"], changed)
                summary = deepcopy(self.summary)
                summary["trials"][0]["training"][0]["stage"]["summary"] = ref
                self.request["summary"] = self.write(f"{recovery.ORIGINAL}/summary.json", summary)
                self.request["progress"] = self.write(f"{recovery.ORIGINAL}/progress.json", summary)
                with self.assertRaisesRegex(ValueError, "before any updates"):
                    self.admit()

    def test_active_reservation_worker_source_change_and_clock_rollback_are_rejected(self):
        self.ledger.reserve("auxiliary-busy", estimate_gpu_seconds=0, shutdown_gpu_seconds=0, metadata={})
        with self.assertRaisesRegex(ValueError, "all charges"):
            self.admit()
        self.ledger.record("auxiliary-busy", allocations=[], outcome="completed", arm_shares={"shared": 1},
                           cpu_seconds=0, wall_seconds=0)
        with patch.object(recovery, "stopped_unit", side_effect=ValueError("worker live")):
            with self.assertRaisesRegex(ValueError, "worker live"):
                self.admit()
        changed = deepcopy(self.service)
        changed["InvocationID"] = "d" * 32
        with patch.object(recovery, "stopped_unit", return_value=changed):
            with self.assertRaisesRegex(ValueError, "service identity"):
                self.admit()
        self.monotonic += history_study.LIMITS["wall_seconds"]
        with self.assertRaisesRegex(ValueError, "expired"):
            self.admit()
        self.monotonic = 1600
        (self.root / "repair.py").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.admit()


if __name__ == "__main__":
    unittest.main()
