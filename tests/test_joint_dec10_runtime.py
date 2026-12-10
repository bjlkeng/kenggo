from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_continuation import resumed_runtime as rt


class DecemberRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        runs = root / "owner/runs"
        self.parent, self.previous, self.run = (runs / name for name in (rt.systemd.STUDY, rt.prior.RUN_NAME, rt.RUN_NAME))
        for folder in (self.parent, self.previous, self.run):
            folder.mkdir(parents=True)
        self.original, self.source = root / "frozen", root / "reviewed"
        self.original.mkdir()
        (self.original / "runs").symlink_to(runs)
        (self.parent / "gpu.lock").touch()
        (self.source / "manifests").mkdir(parents=True)
        frozen = {"schema": "kyu_joint_freeze_v1", "source": rt.prior.ORIGINAL_SOURCE, "protocol": {
            "bead": "kenggo-0nb.9", "start_utc": rt.systemd.START, "game_cutoff_utc": rt.systemd.GAME_END,
            "deadline_utc": rt.systemd.END, "four_core_affinity": rt.CPUS, "gpu": rt.prior.GPU}}
        for folder in (self.parent, self.previous, self.run):
            rt.create(folder / "freeze.json", frozen)
        self.pin = rt.fingerprint(self.parent / "freeze.json")
        self.paths = self.parent, self.previous, self.run, self.pin
        window = {"start_utc": rt.START, "game_cutoff_utc": rt.GAME_END, "end_utc": rt.END,
                  "freeze_sha256": self.pin, "previous_costs_sha256": rt.PREVIOUS_COSTS_PIN}
        rt.create(self.source / rt.WINDOW_FILE, window)
        rt.create(self.run / "window.json", window)
        self.clock = {"utc": "2026-12-10T21:40:00+00:00", "monotonic_s": 1.0, "boot_id": "test-boot"}
        self.commit = "a" * 40
        self.identity = {"commit": self.commit, "tree": "b" * 40}
        self.inv = "10" * 16
        self.gpu = {"device": rt.prior.GPU, "uuid": "frozen", "compute_pids": []}
        for module in (rt, rt.prior):
            self.stack.enter_context(patch.object(module, "SOURCE", self.source))
            self.stack.enter_context(patch.object(module, "ORIGINAL", self.original))
            self.mock(module, "clock_identity", self.clock)
        self.stack.enter_context(patch.object(rt, "FREEZE", self.pin))
        self.mock(rt.systemd, "clock_identity", self.clock)
        self.mock(rt, "_source", self.identity)
        self.mock(rt.prior, "_check_inputs", None)
        self.mock(rt, "_baseline", None)
        self.mock(rt.prior, "_gpu_idle", self.gpu)
        self.mock(rt.os, "sched_getaffinity", set(rt.CPUS))
        self.mock(rt.systemd, "_active_pids", [])
        self.mock(rt.systemd, "_require_absent_unit", None)
        self.mock(rt.systemd, "_submitted_argv_matches", True)
        old = {"cpu_seconds": 7, "gpu_reserved_seconds": 4, "operations": [], "preparation": []}
        stopped = {"cpu_seconds": 13, "gpu_reserved_seconds": 5, "operations": [],
                   "unmetered_local_cpu_seconds_upper_bound": 99}
        self.mock(rt, "_archives", (old, stopped))
        self.mock(rt, "_environment", side_effect=lambda _, device: {
            "CUDA_VISIBLE_DEVICES": "0" if device == "gpu" else "", "NVIDIA_TF32_OVERRIDE": "0",
            "PYTHONPATH": f"{self.original}/tools:{self.original}/src"})
        self.mock(rt.systemd, "remaining", side_effect=lambda stamp: {rt.START: -180, rt.GAME_END: 80, rt.END: 100}[stamp])
        self.submit = self.mock(rt.subprocess, "run", subprocess.CompletedProcess([], 0, "", ""))

    def mock(self, target, name, value=None, **kw):
        return self.stack.enter_context(patch.object(target, name, return_value=value, **kw))

    def prepare(self):
        rt.create(self.run / "remainder.json", {"freeze_sha256": self.pin})

    def state(self, unit, inv):
        return {"Id": unit, "LoadState": "loaded", "MainPID": "0", "ExecMainPID": "70", "TasksCurrent": "0",
                "ActiveState": "failed", "SubState": "failed", "ControlGroup": "", "CPUAccounting": "yes",
                "CPUQuotaPerSecUSec": "4s", "CPUAffinity": "0-3 6-9", "RuntimeMaxUSec": "1min",
                "ExecMainStartTimestampMonotonic": "2000000", "ExecMainExitTimestampMonotonic": "4000000",
                "ExecMainStatus": "7", "ExecMainCode": "1", "Result": "exit-code", "CPUUsageNSec": "4000000000",
                "Type": "exec", "Restart": "no", "NRestarts": "0", "RemainAfterExit": "yes",
                "KillMode": "control-group", "TimeoutStopUSec": "3s", "RestrictAddressFamilies": "AF_UNIX AF_NETLINK",
                "Slice": "app.slice", "WorkingDirectory": str(self.original), "InvocationID": inv}

    def test_before_preparation_only_cpu_bootstrap_can_run_and_all_failures_are_measured(self):
        with self.assertRaises(FileNotFoundError):
            rt.run_aux(*self.paths, "probe", "gpu", 30, ["/bin/false"])
        with self.assertRaisesRegex(ValueError, "CPU"):
            rt.run_aux(*self.paths, "probe", "gpu", 30, ["/bin/false"], preparation=True)
        name = rt.systemd.AUX_PREFIX + "resume-bad-check.service"
        fields = self.mock(rt.systemd, "unit_fields", self.state(name, "20" * 16))
        self.mock(rt.systemd.time, "monotonic", 1.0)
        self.assertEqual(rt.run_aux(*self.paths, "bad-check", "cpu", 30, ["/bin/false"], preparation=True), 7)
        start = rt.read(self.run / "operations/resume-bad-check/start.json")
        self.assertEqual((start["cwd"], start["limit_seconds"], start["affinity"]), (str(self.original), 30, rt.CPUS))
        self.assertIn("--setenv=CUDA_VISIBLE_DEVICES=", start["systemd_command"])
        self.assertIn("--property=RuntimeMaxSec=34s", start["systemd_command"])
        with self.assertRaises(FileExistsError):
            rt.run_aux(*self.paths, "bad-check", "cpu", 30, ["/bin/false"], preparation=True)
        self.submit.return_value = subprocess.CompletedProcess([], 3, "", "rejected")
        fields.return_value = {"Id": rt.systemd.AUX_PREFIX + "resume-rejected.service", "LoadState": "not-found"}
        self.assertEqual(rt.run_aux(*self.paths, "rejected", "cpu", 30, ["/bin/false"], preparation=True), 3)
        self.prepare()
        self.submit.return_value = subprocess.CompletedProcess([], 0, "", "")
        request = rt.launch(*self.paths, self.commit)
        self.assertEqual([r["exit"] for r in request["prelaunch_operations"]], [7, 3])
        state = self.state(rt.UNIT, self.inv)
        self.mock(rt.prior, "_unit", state)
        account = rt.settle(*self.paths)
        self.assertEqual(account["path"], f"accounting/service-{self.inv}.json")
        book = rt.costs(*self.paths)
        self.assertEqual((book["cpu_seconds"], book["gpu_reserved_seconds"]), (21, 7))
        self.assertEqual((book["window_cpu_seconds"], book["window_gpu_reserved_seconds"]), (8, 2))
        self.assertEqual(book["previous"]["sha256"], rt.PREVIOUS_COSTS_PIN)
        self.assertEqual(book["original"]["sha256"], rt.prior.OLD_COSTS_PIN)
        self.assertEqual(book["operations"], request["prelaunch_operations"])
        state["CPUUsageNSec"] = "4000000001"
        with self.assertRaisesRegex(ValueError, "differs"):
            rt.settled_receipt(*self.paths)
        state["CPUUsageNSec"] = "4000000000"
        (self.run / "operations/resume-bad-check/receipt.json").unlink()
        with self.assertRaises(FileNotFoundError):
            rt.costs(*self.paths)

    def test_new_window_and_one_use_command_preserve_the_two_older_runs(self):
        self.prepare()
        (self.run / "blocks").mkdir()
        with self.assertRaises(FileExistsError):
            rt.launch(*self.paths, self.commit)
        self.submit.assert_not_called()
        (self.run / "blocks").rmdir()
        self.submit.return_value = subprocess.CompletedProcess([], 1, "", "rejected")
        with self.assertRaises(subprocess.CalledProcessError):
            rt.launch(*self.paths, self.commit)
        req = rt.read(self.run / rt.REQUEST)
        self.assertEqual(req["argv"], [str(self.original / ".cache/venvs/cuda/bin/python"),
            str(self.source / "tools/joint_continuation/resumed_run.py"), *map(str, self.paths[:3]),
            "--freeze-sha256", self.pin])
        self.assertIn("--property=RuntimeMaxSec=60s", req["systemd_command"])
        self.assertIn("--working-directory=" + str(self.original), req["systemd_command"])
        self.assertEqual((req["window_sha256"], req["previous_account_sha256"]),
                         (rt.fingerprint(self.run / "window.json"), rt.PREVIOUS_ACCOUNT_PIN))
        with self.assertRaises(FileExistsError):
            rt.launch(*self.paths, self.commit)
        self.submit.assert_called_once()
        self.assertEqual({p.name for p in self.parent.iterdir()}, {"freeze.json", "gpu.lock"})
        self.assertEqual({p.name for p in self.previous.iterdir()}, {"freeze.json"})

    def test_origin_checks_original_modules_argv_cpu_and_deadline_before_gpu_work(self):
        self.prepare()
        req = rt.launch(*self.paths, self.commit)
        state = self.state(rt.UNIT, self.inv)
        state.update(MainPID=str(os.getpid()), ExecMainPID=str(os.getpid()), SubState="running",
                     ControlGroup="/user.slice/" + rt.UNIT, ExecMainExitTimestampMonotonic="0")
        process = {"pid": os.getpid(), "argv": req["argv"], "affinity": rt.CPUS, "cgroup": state["ControlGroup"]}
        self.mock(rt.prior, "_unit", state)
        self.mock(rt.prior, "process_identity", process)
        self.mock(rt.prior, "remaining", 200)
        self.mock(Path, "cwd", self.original)
        self.stack.enter_context(patch.dict(os.environ, {**req["environment"], "INVOCATION_ID": self.inv}))
        def spec(name):
            path = self.original / ("src/kenggo/__init__.py" if name == "kenggo" else f"tools/{name}.py")
            return SimpleNamespace(origin=str(path))
        specs = self.mock(rt.prior.util, "find_spec", side_effect=spec)
        origin = rt.service_origin(*self.paths)
        self.assertEqual(origin["resumed_source"], self.identity)
        self.assertEqual(origin["systemd"]["InvocationID"], self.inv)
        specs.side_effect = lambda _: SimpleNamespace(origin="/foreign/game.py")
        with self.assertRaisesRegex(ValueError, "different checkout"):
            rt.service_origin(*self.paths)
        specs.side_effect = spec
        process["affinity"] = [0]
        with self.assertRaisesRegex(ValueError, "controller process"):
            rt.service_origin(*self.paths)
        process.update(affinity=rt.CPUS, argv=[*req["argv"], "extra"])
        with self.assertRaisesRegex(ValueError, "argv"):
            rt.service_origin(*self.paths)
        process.update(argv=req["argv"])
        state["ExecMainStartTimestampMonotonic"] = str(200000 * 10**6)
        with self.assertRaisesRegex(ValueError, "late"):
            rt.service_origin(*self.paths)

    def test_priors_must_be_empty_and_local_records_cannot_alias_an_old_run(self):
        archived = self.state(rt.prior.UNIT, rt.PREVIOUS_INVOCATION)
        current = dict(archived)
        fields = self.mock(rt.systemd, "unit_fields", current)
        receipt = {"service": archived, "cpu_ns": 4000000000, "gpu_reserved_seconds": 2,
                   "boot_id": self.clock["boot_id"]}
        rt._closed(rt.prior.UNIT, receipt)
        current["CPUUsageNSec"] = "1"
        with self.assertRaisesRegex(ValueError, "differs"):
            rt._closed(rt.prior.UNIT, receipt)
        fields.return_value = {"Id": rt.prior.UNIT, "LoadState": "not-found"}
        rt._closed(rt.prior.UNIT, receipt)
        with patch.object(rt.systemd, "_active_pids", return_value=[9]), self.assertRaisesRegex(ValueError, "reservation"):
            rt._closed(rt.prior.UNIT, receipt)
        (self.run / "operations").symlink_to(self.previous)
        with self.assertRaisesRegex(ValueError, "local path"):
            rt.run_aux(*self.paths, "prep", "cpu", 30, ["/bin/true"], preparation=True)
        with self.assertRaisesRegex(ValueError, "local path"):
            rt._local(self.run, "../" + rt.prior.RUN_NAME + "/freeze.json")
        self.submit.assert_not_called()

    def test_only_the_new_window_bounds_auxiliary_jobs(self):
        with patch.object(rt.systemd, "remaining", side_effect=lambda stamp: 5):
            with self.assertRaisesRegex(ValueError, "inside the allowance"):
                rt.run_aux(*self.paths, "early", "cpu", 30, ["/bin/true"], preparation=True)
        with patch.object(rt.systemd, "remaining", side_effect=lambda stamp: -50 if stamp == rt.START else 5):
            with self.assertRaisesRegex(ValueError, "deadline"):
                rt.run_aux(*self.paths, "late", "cpu", 30, ["/bin/true"], preparation=True)
        self.submit.assert_not_called()
