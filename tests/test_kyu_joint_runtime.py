import json
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_joint_runtime as runtime


class JointRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.run = directory / "author" / "runs" / runtime.STUDY
        self.run.mkdir(parents=True)
        self.clone = directory / "immutable"
        self.clone.mkdir()
        (self.clone / "runs").symlink_to(self.run.parent, target_is_directory=True)
        for name in (".cache/venvs/cuda/bin/python", "tools/run_kyu_joint.py"):
            path = self.clone / name
            path.parent.mkdir(parents=True)
            path.touch()
        self.source = {"commit": "a" * 40, "tree": "b" * 40}
        protocol = {"bead": "kenggo-0nb.9", "start_utc": runtime.START, "game_cutoff_utc": runtime.GAME_END,
                    "deadline_utc": runtime.END, "four_core_affinity": runtime.CPUS, "gpu": runtime.GPU}
        self.frozen = {"schema": "kyu_joint_freeze_v1", "protocol": protocol, "source": self.source}
        runtime.create(self.run / "freeze.json", self.frozen)
        self.pin = runtime.fingerprint(self.run / "freeze.json")
        self.stack.enter_context(patch.object(runtime, "ROOT", self.clone))
        self.stack.enter_context(patch.object(runtime, "_active_pids", return_value=[]))
        self.stack.enter_context(patch.object(runtime.os, "sched_getaffinity", return_value=runtime.CPUS))
        self.stack.enter_context(patch("kyu_joint_schedule.source_identity", return_value=self.source))
        self.stack.enter_context(patch.object(runtime, "remaining", side_effect=lambda s: -300 if s == runtime.START else 80))
        self.stack.enter_context(patch.object(runtime, "clock_identity",
                                              return_value={"boot_id": "test", "utc": "test", "monotonic_s": 1.0}))
        self.fields = self.stack.enter_context(patch.object(runtime, "unit_fields", return_value={
            "Id": runtime.UNIT, "LoadState": "not-found", "ControlGroup": "", "InvocationID": ""}))
        self.similar = self.stack.enter_context(patch.object(runtime.subprocess, "check_output", return_value=""))
        self.submit = self.stack.enter_context(patch.object(runtime.subprocess, "run", return_value=
                                                            subprocess.CompletedProcess([], 0, "", "")))

    def test_one_use_absolute_cuda_launch_binds_freeze_and_service(self):
        self.similar.return_value = "kenggo-e4-joint-calibration-copy.service loaded active running"
        with self.assertRaisesRegex(ValueError, "Another joint-calibration"):
            runtime.launch(self.run, self.pin)
        self.assertFalse((self.run / "launch-request.json").exists())
        self.similar.return_value = ""
        request = runtime.launch(self.run, self.pin)
        self.assertEqual(request["argv"], [str(self.clone / ".cache/venvs/cuda/bin/python"),
                                          str(self.clone / "tools/run_kyu_joint.py"), str(self.run),
                                          "--freeze-sha256", self.pin])
        self.assertEqual(request["environment"]["PYTHONPATH"], str(self.clone / "src"))
        self.assertEqual(request["environment"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(request["environment"]["UV_OFFLINE"], "1")
        self.assertTrue({"--property=CPUQuota=400%", "--property=CPUAffinity=0 1 2 3 6 7 8 9",
                         "--property=Restart=no", "--property=RemainAfterExit=yes",
                         "--property=RestrictAddressFamilies=AF_UNIX AF_NETLINK",
                         "--property=RuntimeMaxSec=60s"}.issubset(request["systemd_command"]))
        self.assertEqual(request, runtime.read(self.run / "launch-request.json"))
        with self.assertRaisesRegex(ValueError, "already"):
            runtime.launch(self.run, self.pin)
        self.submit.assert_called_once()

    def test_rejected_submission_keeps_its_single_use_request(self):
        self.submit.return_value = subprocess.CompletedProcess([], 1, "", "rejected")
        with self.assertRaises(subprocess.CalledProcessError):
            runtime.launch(self.run, self.pin)
        self.assertEqual(runtime.read(self.run / "launch-submission.json")["returncode"], 1)
        with self.assertRaisesRegex(ValueError, "already"):
            runtime.launch(self.run, self.pin)
        self.submit.assert_called_once()

    def test_launch_requires_original_freeze_clock_and_no_outstanding_gpu(self):
        with self.assertRaisesRegex(ValueError, "SHA256 differs"):
            runtime.launch(self.run, "0"*64)
        (self.run / "technical-preflight-v1").mkdir()
        (self.run / "technical-preflight-v1/start.json").touch()
        with self.assertRaisesRegex(ValueError, "reservation"):
            runtime.launch(self.run, self.pin)
        with patch.object(runtime, "remaining", side_effect=lambda s: -1 if s == runtime.START else 10):
            with self.assertRaisesRegex(ValueError, "deadline"):
                runtime._limit(600, runtime.GAME_END)
        self.submit.assert_not_called()

    def test_settle_rejects_workers_stale_identity_and_changed_counters(self):
        request = runtime.launch(self.run, self.pin)
        inv = "12" * 16
        state = {"Id": runtime.UNIT, "ControlGroup": "", "MainPID": "0", "TasksCurrent": "1",
                 "CPUAccounting": "yes", "CPUQuotaPerSecUSec": "4s", "CPUAffinity": "0-3 6-9",
                 "SubState": "failed", "CPUUsageNSec": "219",
                 "InvocationID": inv, "ExecMainStartTimestampMonotonic": "2000000",
                 "ExecMainExitTimestampMonotonic": "4000000", "ExecMainPID": "70",
                 "ExecStart": "{ path=x ; argv[]=bad ; pid=70 }"}
        self.fields.return_value = state
        actual = self.stack.enter_context(patch.object(runtime, "_service_command", return_value=["unexpected"]))
        with self.assertRaisesRegex(ValueError, "no workers"):
            runtime.settle(self.run, self.pin)
        state["TasksCurrent"] = "[not set]"
        with self.assertRaisesRegex(ValueError, "one-use launch"):
            runtime.settle(self.run, self.pin)
        state["ExecStart"] = "{ path=x ; argv[]=" + " ".join(request["argv"]) + " ; pid=70 }"
        actual.return_value = request["argv"]
        saved = runtime.settle(self.run, self.pin)
        self.assertEqual((saved["cpu_ns"], saved["gpu_reserved_seconds"]), (219, 2))
        self.assertEqual(runtime.settle(self.run, self.pin), saved)
        state["CPUUsageNSec"] = "221"
        with self.assertRaisesRegex(ValueError, "changed"):
            runtime.settle(self.run, self.pin)

    def test_accounting_preserves_multiline_arguments_and_argument_boundaries(self):
        unit = "kenggo-joint-aux-accounting-example.service"
        args = ["/usr/bin/timeout", "30", "python", "-c", "print(1)\nprint(2)", "two words"]
        state = {"Id":unit,"ExecMainPID":"70","ExecMainStartTimestampMonotonic":"20",
                 "ExecMainExitTimestampMonotonic":"40","ExecStart":"{ path=/usr/bin/timeout ; argv[]=truncated"}
        entry = [args[0],args,False,10,20,30,40,70,1,0]
        def check(command, **kwargs):
            if "GetUnit" in command:
                return '{"type":"o","data":["/org/freedesktop/systemd1/unit/example"]}'
            return json.dumps({"type":"a(sasbttttuii)","data":[entry]})
        with patch.object(runtime.subprocess, "check_output", side_effect=check):
            self.assertTrue(runtime._submitted_argv_matches(state,args))
            self.assertFalse(runtime._submitted_argv_matches(state,[*args[:-1],"two","words"]))
            self.assertFalse(runtime._submitted_argv_matches({**state,"ExecMainPID":"71"},args))

    def test_gpu_aux_refuses_active_production_and_label_reuse(self):
        runtime.launch(self.run, self.pin)
        with self.assertRaisesRegex(ValueError, "GPU reservation"):
            runtime.run_aux(self.run, "gpu-demo", "gpu", 30, ["echo", "hello"])
        self.assertFalse((self.run / "operations/gpu-demo").exists())
        with self.assertRaises(ValueError):
            runtime.run_aux(self.run, "../other", "cpu", 30, ["true"])
        (self.run / "operations/cpu-demo").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            runtime.run_aux(self.run, "cpu-demo", "cpu", 30, ["true"])

    def test_costs_include_rejected_jobs_and_require_the_original_preflight_pins(self):
        request = runtime.launch(self.run, self.pin)
        inv = "12"*16
        accounting = self.run / "accounting"
        accounting.mkdir()
        runtime.create(accounting / f"service-{inv}.json", {"service": {"Id": runtime.UNIT},
                       "invocation": inv, "freeze_sha256": self.pin, "cpu_ns": 3_000_000_000,
                       "gpu_reserved_seconds": 1.5, "launch_request_sha256": runtime.fingerprint(self.run / "launch-request.json")})
        book = self.run / "operations/deck-v1"
        book.mkdir(parents=True)
        deck = book / "time.txt"
        deck.write_text("1.50 user_s 0.50 system_s 2.00 elapsed_s\n")
        human = self.run / "human-preflight/costs-v1.json"
        human.parent.mkdir()
        runtime.create(human, {"cpu_seconds": 4, "reserved_gpu_seconds_upper_bound": 3})
        tech = self.run / "technical-preflight-v1/service-accounting.json"
        tech.parent.mkdir()
        runtime.create(tech, {"cpu_ns": 5_000_000_000, "gpu_reserved_seconds": 4, "invocation_id": "23"*16})
        extra = self.run / "operations/rejected"
        extra.mkdir()
        runtime.create(extra / "start.json", request)
        for key, file in (("HUMAN_COST_PIN", human), ("DECK_TIME_PIN", deck), ("TECHNICAL_COST_PIN", tech)):
            self.stack.enter_context(patch.object(runtime, key, runtime.fingerprint(file)))
        with self.assertRaises(FileNotFoundError):
            runtime.costs(self.run, self.pin)
        runtime.create(extra / "receipt.json", {"name": "rejected", "start_sha256": runtime.fingerprint(extra / "start.json"),
                       "unit": runtime.AUX_PREFIX + "rejected.service", "invocation": None,
                       "exit": 1, "cpu_ns": 0, "gpu_reserved_seconds": 0})
        total = runtime.costs(self.run, self.pin)
        self.assertEqual(total["cpu_seconds"], 14)
        self.assertEqual(total["gpu_reserved_seconds"], 8.5)
        self.assertEqual(total["operations"][0]["exit"], 1)
        deck.write_text("2.00 user_s 1.00 system_s 3.00 elapsed_s\n")
        with self.assertRaisesRegex(ValueError, "deck timing"):
            runtime.costs(self.run, self.pin)
