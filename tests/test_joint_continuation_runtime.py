from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_continuation import runtime


class ContinuationRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.parent, self.run = self.root / "sealed", self.root / "continuation"
        self.parent.mkdir()
        self.run.mkdir()
        (self.parent / "gpu.lock").touch()
        runtime.create(self.run / "remainder.json", {"test": True})
        self.pin = runtime.FREEZE
        self.commit = "a" * 40
        self.inv = "01" * 16
        self.source = {"commit": self.commit, "tree": "b" * 40}
        self.clock = {"utc": "2026-12-07T12:30:00+00:00", "boot_id": "test", "monotonic_s": 1.0}
        self.mock(runtime, "clock_identity", self.clock)

    def mock(self, module, method, value):
        return self.stack.enter_context(patch.object(module, method, return_value=value))

    def launch(self):
        return runtime.launch(self.parent, self.run, self.pin, self.commit)

    def fake_launch(self, exit_code=0):
        (self.run / "accounting").mkdir()
        (self.run / runtime.FAILED_ACCOUNT).touch()
        self.mock(runtime, "_failed_startup", {"sha256": runtime.FAILED_ACCOUNT_PIN})
        self.mock(runtime, "_study", {"source": runtime.ORIGINAL_SOURCE})
        self.mock(runtime, "_source", self.source)
        self.mock(runtime, "_check_inputs", None)
        self.mock(runtime, "_check_remainder", None)
        self.mock(runtime, "_original_account", ({}, {}))
        self.mock(runtime, "_original_operations", None)
        self.mock(runtime, "_environment", {"PYTHONPATH": "frozen"})
        self.mock(runtime, "_gpu_idle", {"compute_pids": []})
        self.mock(runtime.os, "sched_getaffinity", runtime.CPUS)
        self.mock(runtime.systemd, "_require_absent_unit", None)
        self.mock(runtime.systemd, "_limit", 60)
        return self.mock(runtime.subprocess, "run", subprocess.CompletedProcess([], exit_code, "", ""))

    def test_refuses_preexisting_work_and_preserves_rejected_single_use_request(self):
        submit = self.fake_launch(exit_code=1)
        (self.run / "blocks").mkdir()
        with self.assertRaises(FileExistsError):
            self.launch()
        submit.assert_not_called()
        (self.run / "blocks").rmdir()
        with self.assertRaises(subprocess.CalledProcessError):
            self.launch()
        req = runtime.read(self.run / runtime.REQUEST)
        self.assertEqual(req["argv"], runtime._argv(self.parent, self.run, self.pin, runtime.SOURCE))
        self.assertEqual(req["continuation_source"], self.source)
        self.assertEqual(req["remainder_sha256"], runtime.fingerprint(self.run / "remainder.json"))
        self.assertIn("--working-directory=" + str(runtime.ORIGINAL), req["systemd_command"])
        self.assertIn("--property=RuntimeMaxSec=60s", req["systemd_command"])
        self.assertEqual(runtime.read(self.run / runtime.SUBMISSION)["returncode"], 1)
        with self.assertRaises(FileExistsError):
            self.launch()
        submit.assert_called_once()
        self.assertEqual(list(self.parent.iterdir()), [self.parent / "gpu.lock"])

    def test_common_and_original_locks_cover_the_full_context(self):
        with runtime.production_locks(self.parent):
            for path in (self.root / ".kenggo-gpu.lock", self.parent / "gpu.lock"):
                with path.open("rb") as other, self.assertRaises(BlockingIOError):
                    runtime.fcntl.flock(other, runtime.fcntl.LOCK_EX | runtime.fcntl.LOCK_NB)
        with runtime.production_locks(self.parent):
            pass

    def state(self, unit, invocation):
        return {"Id": unit, "InvocationID": invocation, "ControlGroup": "", "MainPID": "0", "ExecMainPID": "70",
                "TasksCurrent": "0", "CPUAccounting": "yes", "CPUQuotaPerSecUSec": "4s", "CPUAffinity": "0-3 6-9",
                "SubState": "failed", "CPUUsageNSec": "7000000000", "ExecMainStartTimestampMonotonic": "2000000",
                "ExecMainExitTimestampMonotonic": "4000000", "ExecMainStatus": "1", "ExecMainCode": "1",
                "Result": "exit-code", "Restart": "no", "NRestarts": "0", "RemainAfterExit": "yes",
                "KillMode": "control-group", "Type": "exec", "Slice": "app.slice", "RuntimeMaxUSec": "1min",
                "TimeoutStopUSec": "3s", "RestrictAddressFamilies": "AF_NETLINK AF_UNIX",
                "WorkingDirectory": str(runtime.ORIGINAL)}

    def test_settlement_binds_the_service_to_its_argv_limits_and_exact_counters(self):
        self.fake_launch()
        self.launch()
        state = self.state(runtime.UNIT, self.inv)
        self.mock(runtime, "_unit", state)
        self.mock(runtime.systemd, "_active_pids", [])
        matches = self.mock(runtime.systemd, "_submitted_argv_matches", False)
        with self.assertRaisesRegex(ValueError, "argv"):
            runtime.settle(self.parent, self.run, self.pin)
        matches.return_value = True
        state["RuntimeMaxUSec"] = "2min"
        with self.assertRaisesRegex(ValueError, "properties"):
            runtime.settle(self.parent, self.run, self.pin)
        state["RuntimeMaxUSec"] = "1min"
        result = runtime.settle(self.parent, self.run, self.pin)
        self.assertEqual((result["cpu_ns"], result["gpu_reserved_seconds"]), (7_000_000_000, 2))
        state["TasksCurrent"] = "[not set]"
        self.assertEqual(runtime.settle(self.parent, self.run, self.pin), result)
        state["CPUUsageNSec"] = "7000000001"
        with self.assertRaisesRegex(ValueError, "differs"):
            runtime.settled_receipt(self.parent, self.run, self.pin)

    def test_live_identity_uses_the_running_main_process_when_systemd_start_clocks_differ(self):
        state = self.state(runtime.UNIT, self.inv)
        state.update(ActiveState="active", SubState="running", MainPID="70", ExecMainExitTimestampMonotonic="0",
                     ControlGroup="/user.slice/" + runtime.UNIT)
        argv = ["/path/python", "/path/run.py", "parent", "run"]
        req = {"argv": argv, "monotonic_s": 1.0, "limit_seconds": 60}
        self.mock(runtime.systemd, "_submitted_argv_matches", False)
        proc = self.mock(runtime, "process_identity", {"pid": 70, "argv": argv, "cgroup": state["ControlGroup"]})
        runtime._properties(state, req)
        proc.return_value = {**proc.return_value, "argv": ["/other", *argv[1:]]}
        with self.assertRaisesRegex(ValueError, "argv"):
            runtime._properties(state, req)

    def test_combined_costs_count_failures_and_refuse_missing_or_duplicate_aux_receipts(self):
        self.mock(runtime, "_failed_startup", {"invocation": runtime.FAILED_INVOCATION,
                                               "cpu_ns": 1000000000, "gpu_reserved_seconds": .25})
        old = {"cpu_seconds": 11, "gpu_reserved_seconds": 6, "preparation": [], "operations": []}
        self.mock(runtime, "_original_account", (old, {"invocation": runtime.OLD_INVOCATION}))
        service = {"invocation": self.inv, "cpu_ns": 5_000_000_000, "gpu_reserved_seconds": 3}
        self.mock(runtime, "settled_receipt", service)
        self.mock(runtime.systemd, "_active_pids", [])
        accounting = runtime._account_file(self.run, service)
        accounting.parent.mkdir()
        runtime.create(accounting, service)
        dest = self.run / "operations/remainder-test"
        dest.mkdir(parents=True)
        unit = runtime.systemd.AUX_PREFIX + dest.name + ".service"
        runtime.create(dest / "start.json", {"name": dest.name, "unit": unit, "device": "gpu"})
        with self.assertRaises(FileNotFoundError):
            runtime.costs(self.parent, self.run, self.pin)
        state = self.state(unit, self.inv)
        record = {"name": dest.name, "unit": unit, "start_sha256": runtime.fingerprint(dest / "start.json"),
                  "device": "gpu", "exit": 1, "invocation": self.inv, "cpu_ns": 7_000_000_000,
                  "wall_seconds": 2, "gpu_reserved_seconds": 2, "service": state}
        receipt = dest / "receipt.json"
        runtime.create(receipt, record)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            runtime.costs(self.parent, self.run, self.pin)
        receipt.unlink()
        record["invocation"] = state["InvocationID"] = "02" * 16
        runtime.create(receipt, record)
        book = runtime.costs(self.parent, self.run, self.pin)
        self.assertEqual((book["cpu_seconds"], book["gpu_reserved_seconds"]), (24, 11.25))
        self.assertEqual(book["failed_startup"]["invocation"], runtime.FAILED_INVOCATION)
        self.assertEqual(book["operations"][0]["exit"], 1)
        self.assertEqual(book["original"]["sha256"], runtime.OLD_COSTS_PIN)
