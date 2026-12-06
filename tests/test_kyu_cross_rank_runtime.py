from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from kyu_cross_rank_runtime import CPUS, create, GPU, read
import kyu_cross_rank_runtime as runtime
from run_cross_rank_selfplay import check_prior, cost_checkpoint, remaining_slots


class CrossRankRuntimeTests(unittest.TestCase):
    def test_shared_production_links_are_ignored_in_a_clean_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            subprocess.run(["git", "init", "--quiet", str(root)], check=True)
            (root / ".gitignore").write_bytes((runtime.ROOT / ".gitignore").read_bytes())
            for name in (".cache", ".venv", "runs"):
                (root / name).symlink_to(runtime.ROOT / name, target_is_directory=True)
                command = ["git", "-C", str(root), "check-ignore", "--quiet", "--", name]
                self.assertEqual(subprocess.run(command).returncode, 0, name)

    def test_hard_stop_settles_a_dead_service_and_keeps_the_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inv = "ab" * 16
            (root / "invocations").mkdir()
            (root / "games" / "one").mkdir(parents=True)
            create(root / "schedule.json", {"slots": [{"id": "one"}, {"id": "two"}]})
            create(root / "freeze.json", {"game_deadline_utc": "2026-12-07T13:00:00Z",
                "schedule": {"path": "schedule.json", "sha256": runtime.fingerprint(root / "schedule.json")}})
            pin = runtime.fingerprint(root / "freeze.json")
            create(root / "invocations" / (inv + ".json"), {"boot_id": "testboot", "freeze_sha256": pin})
            state = {"InvocationID": inv, "Result": "timeout", "MainPID": "0", "SubState": "failed",
                     "CPUUsageNSec": "4500000", "ExecMainStartTimestampMonotonic": "200", "ExecMainExitTimestampMonotonic": "2200"}
            view = {"service": state, "boot_id": "testboot", "service_pids": [94]}
            with patch.object(runtime, "status", return_value=view):
                with self.assertRaises(ValueError):
                    runtime.terminal(root, pin)
                self.assertFalse((root / "production-stop.json").exists())
                view["service_pids"] = []
                stop = runtime.terminal(root, pin)
                self.assertEqual((stop["attempted"], stop["scheduled"], stop["invocation"]), (1, 2, inv))
                self.assertEqual(runtime.terminal(root, pin), stop)
                self.assertEqual(read(root / "accounting" / ("service-" + inv + ".json"))["cpu_ns"], 4500000)
                self.assertTrue((root / "games" / "one").is_dir())
                self.assertFalse((root / "games" / "two").exists())

    def test_early_exit_uses_the_actual_systemd_command_and_retains_startup_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inv = "da" * 16
            (root / "launch-requests").mkdir()
            create(root / "freeze.json", {"source_commit": "a" * 40})
            pin = runtime.fingerprint(root / "freeze.json")
            argv = ["/clone/.cache/venvs/cuda/bin/python", "/clone/tools/run_cross_rank_selfplay.py", "run",
                    str(root), "--freeze-sha256", pin]
            create(root / "launch-requests/request-001.json", {"argv": argv, "freeze_sha256": pin,
                   "resume": False, "monotonic_s": .9, "utc": "2026-12-06T02:00:00+00:00", "boot_id": "boot"})
            system = {"Id": runtime.UNIT, "InvocationID": inv, "MainPID": "0", "ExecMainPID": "23",
                      "SubState": "failed", "ExecStart": "unrelated", "ExecMainStartTimestampMonotonic": "1000000",
                      "ExecMainExitTimestampMonotonic": "2000000", "CPUUsageNSec": "123", "Result": "exit-code"}
            with patch.object(runtime, "status", return_value={"service": system, "boot_id": "boot", "service_pids": []}):
                with self.assertRaises(ValueError):
                    runtime.settle(root, pin)
                self.assertFalse((root / "origin.json").exists())
                system["ExecStart"] = "{ path=" + argv[0] + " ; argv[]=" + " ".join(argv) + " ; pid=23 ; status=1 }"
                receipt = runtime.settle(root, pin)
                self.assertEqual(receipt["cpu_ns"], 123)
                self.assertEqual(receipt["gpu_reserved_seconds"], 1)
                self.assertEqual(read(root / "origin.json")["source"], "retained_launch_request")
                check_prior(root, pin, True)

    def test_two_pair_checkpoint_prices_by_panel_without_outcome_fields(self):
        slots=[{"id":str(i),"panel":p} for i,p in enumerate(("raw","search","raw","search"))]
        freeze={"cost_checkpoint_slots":4,"gpu":GPU,"cpu_affinity":CPUS,"scheduled_games":{"raw":10,"search":6},
                "game_deadline_utc":"2099-01-01T00:00:00Z","cost_checkpoint":{"max_fault_or_unverified_fraction":.10}}
        identity={"device":GPU,"affinities":{k:[CPUS] for k in ("worker","native","cuda_engine")}}
        with tempfile.TemporaryDirectory() as td:
            run=Path(td)
            for s in slots:
                dest=run/"games"/s["id"];dest.mkdir(parents=True)
                create(dest/"receipt.json", {"slot":s,"id":s["id"],"freeze_sha256":"pin","verified":True,"identity":identity,
                          "wall_s":8 if s["panel"]=="raw" else 24})
            gate=cost_checkpoint(run,slots,freeze,"pin",16)
            self.assertTrue(gate["continue"])
            self.assertEqual(gate["remaining_projection_s"],40)
            self.assertEqual(gate["faults"],{})
            (run/"games"/"2"/"receipt.json").unlink()
            gate=cost_checkpoint(run,slots,freeze,"pin",16)
            self.assertFalse(gate["continue"])
            self.assertEqual(gate["fault_or_unverified_fraction"],.25)
            self.assertEqual(remaining_slots(run,slots),[])

    def test_exclusive_evidence_and_no_unmetered_resume(self):
        with tempfile.TemporaryDirectory() as td:
            run=Path(td)
            check_prior(run,"pin",False)
            (run/"invocations").mkdir()
            create(run/"invocations"/"test.json",{"freeze_sha256":"pin"})
            with self.assertRaises(FileExistsError):
                create(run/"invocations"/"test.json",{"freeze_sha256":"other"})
            self.assertEqual(read(run/"invocations"/"test.json")["freeze_sha256"],"pin")
            with self.assertRaises(ValueError):
                check_prior(run,"pin",False)
            with self.assertRaises(FileNotFoundError):
                check_prior(run,"pin",True)
            (run/"accounting").mkdir()
            create(run/"accounting"/"service-test.json",{"freeze_sha256":"pin","cpu_ns":3,"service":{"InvocationID":"test"}})
            check_prior(run,"pin",True)
            create(run/"production-stop.json",{"reason":"finished"})
            with self.assertRaises(FileExistsError):
                check_prior(run,"pin",True)
