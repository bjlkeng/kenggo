"""The new runtime reuses one allowance and accounts failed commands."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

from kenggo.checkpoints import restore_rng, rng_state, save_json
from kenggo.continuation_data import reference
from kenggo.history_jobs import history_probe
from kenggo.history_runtime import auxiliary, process
from kenggo.resource_ledger import BudgetLedger


class HistoryRuntimeTests(unittest.TestCase):
    def prepare(self, root, seconds=7200):
        root = Path(root)
        plan = root / "plan.json"
        save_json(plan, {"budget_id": "fixture-history", "parameters": {"output": str(root)}})
        limits = {"wall_seconds": 259200, "gpu_seconds": 259200, "cpu_seconds": 388800}
        save_json(root / "session.json", {"schema": "e3_history_study_v1", "plan": reference(plan),
            "limits": limits, "deadline_utc": (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(),
            "controller_identity": {"boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                                    "monotonic_launch": time.monotonic()}})
        return BudgetLedger.create(root / "resources.json", budget_id="fixture-history", gpu_seconds=259200)

    def test_success_and_failure_charge_the_same_ledger_without_retry(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = self.prepare(root)
            for code, label in ((0, "ok"), (3, "failed")):
                result = auxiliary(root, label, [sys.executable, "-c", f"raise SystemExit({code})"], wall=5, cpu=5)
                self.assertEqual(result["status"], "completed" if code == 0 else "failed")
            entries = ledger.snapshot()["state"]["entries"]
            self.assertEqual(len(entries), 4)
            self.assertGreaterEqual(sum(entry["cpu_seconds"] for entry in entries), 120)
            self.assertEqual(sum(entry["gpu_seconds"] for entry in entries), 0)
            with self.assertRaises(Exception):
                auxiliary(root, "ok", [sys.executable, "-c", "pass"], wall=5, cpu=5)
            self.assertEqual(len(ledger.snapshot()["state"]["entries"]), 4)

    def test_expired_deadline_cannot_open_new_job_or_reset_budget(self):
        with tempfile.TemporaryDirectory() as root:
            ledger = self.prepare(root, seconds=-1)
            with self.assertRaises(TimeoutError):
                auxiliary(root, "too-late", [sys.executable, "-c", "pass"], wall=5, cpu=5)
            self.assertFalse((Path(root) / "auxiliary").exists())
            self.assertEqual(ledger.snapshot()["state"]["entries"], [])

    def test_recovery_health_uses_the_original_ledger_and_never_creates_one(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            ledger = self.prepare(root)
            recovered = root / "recovery"
            recovered.mkdir()
            session = json.loads((root / "session.json").read_text())
            save_json(recovered / "session.json", {**session, "ledger_path": str(ledger.path)})
            auxiliary(recovered, "recovered", [sys.executable, "-c", "pass"], wall=5, cpu=5)
            self.assertEqual(len(ledger.snapshot()["state"]["entries"]), 2)
            self.assertFalse((recovered / "resources.json").exists())
            ledger.path.unlink()
            with self.assertRaises(FileNotFoundError):
                auxiliary(recovered, "missing", [sys.executable, "-c", "pass"], wall=5, cpu=5)
            self.assertFalse(ledger.path.exists())

    def test_process_identity_and_synthetic_history_gradient(self):
        self.addCleanup(restore_rng, rng_state())
        first, second = process(os.getpid()), process(os.getpid())
        self.assertEqual(first["startticks"], second["startticks"])
        self.assertGreater(first["startticks"], 0)
        self.assertIn("history64", history_probe("cpu"))


if __name__ == "__main__":
    unittest.main()
