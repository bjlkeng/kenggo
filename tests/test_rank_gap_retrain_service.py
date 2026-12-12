import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_rank_gap_retrain as runtime


class PhaseAccountingTests(unittest.TestCase):
    def test_queue_can_wait_for_an_unregistered_or_running_training_worker(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            self.assertIsNone(runtime.settled(run, "training"))
            (run / "operations").mkdir()
            runtime.create(run / "operations/started-training.json", {})
            with patch.object(runtime, "unit_fields", return_value={"SubState": "running", "MainPID": "77"}):
                self.assertIsNone(runtime.settled(run, "training"))
            self.assertFalse((run / "training").exists())

    def test_a_stopped_failed_phase_retains_its_actual_resource_use_once(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "operations").mkdir()
            started = {"boot_id": "boot", "systemd": {"InvocationID": "first"}}
            runtime.create(run / "operations/started-matches.json", started)
            service = {"SubState": "failed", "MainPID": "0", "InvocationID": "first", "NRestarts": "0",
                       "CPUAffinity": "0-3 6-9", "CPUQuotaPerSecUSec": "4s", "Result": "exit-code",
                       "ExecMainStartTimestampMonotonic": "1000000", "ExecMainExitTimestampMonotonic": "9250000",
                       "CPUUsageNSec": "7812300000", "ExecMainStatus": "1"}
            with (patch.object(runtime, "unit_fields", side_effect=lambda unit: dict(service)),
                  patch.object(runtime, "_active_pids", return_value=[]),
                  patch.object(runtime, "clock_identity", return_value={"boot_id": "boot"})):
                first = runtime.settled(run, "matches")
                self.assertEqual(runtime.settled(run, "matches"), first)
                self.assertEqual((first["cpu_seconds"], first["gpu_reservation_seconds"], first["exit_status"]),
                                 (7.8123, 8.25, 1))
                service["InvocationID"] = "replacement"
                with self.assertRaises(ValueError):
                    runtime.settled(run, "matches")
                self.assertEqual(runtime.read(run / "matches/service-costs.json"), first)
