from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from finish_kyu_joint import summarize
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_evidence import admit
from kyu_joint_runtime import UNIT
from kyu_joint_schedule import CONFIG, digest, old_inputs, recipe


class InterruptedCompletionTests(unittest.TestCase):
    def test_settled_timeout_keeps_every_admitted_slot_and_creates_no_game(self):
        cfg = read(CONFIG)
        old = old_inputs(cfg)["selected_rules"]
        methods = cfg["controls"] + cfg["candidate_order"]
        source = {"commit": "1"*40, "tree": "2"*40}
        frozen = {"protocol": cfg, "source": source,
                  "openings": [{"opening": i, "cohort": str(i%2), "actions": [*range(7), i+7],
                                "d4_sha256": digest(i)} for i in range(1, 115)],
                  "recipes": {m: {r: recipe(m,r,cfg,old) for r in old} for m in methods}}
        inv = "f"*32
        state = {"Id": UNIT, "MainPID": "0", "ControlGroup": "", "TasksCurrent": "0", "Result": "timeout",
                 "SubState": "failed", "InvocationID": inv, "ExecMainStatus": "15", "CPUUsageNSec": "900000000"}
        with (tempfile.TemporaryDirectory() as work,
              patch("kyu_joint_runtime.unit_fields", return_value=state),
              patch("kyu_joint_runtime._active_pids", return_value=[])):
            run = Path(work)
            for folder in ("accounting","schedules","blocks","invocations","games"):
                (run/folder).mkdir()
            create(run/"freeze.json", frozen)
            pin = fingerprint(run/"freeze.json")
            create(run/"launch-request.json", {"unit": UNIT, "source": source, "freeze_sha256": pin, "boot_id": "boot"})
            create(run/"accounting"/("service-"+inv+".json"), {"freeze_sha256": pin, "service": state, "source": source,
                   "cpu_ns": 900000000, "boot_id": "boot", "invocation": inv, "gpu_reserved_seconds": 1.5,
                   "launch_request_sha256": fingerprint(run/"launch-request.json")})
            admit(run,frozen,pin,"00-probe",{"stage":"probe","methods":[],"pairs":2,"offset":0})
            admit(run,frozen,pin,"01-screen-gate",{"stage":"screen","methods":methods,"pairs":2,"offset":0})
            with redirect_stdout(StringIO()):
                summarize(run,pin,run/"summary.json")
            summary = read(run/"summary.json")
            self.assertEqual(summary["production_stop"]["reason"], "interrupted_service_timeout")
            self.assertEqual(summary["verification"]["admitted_with_probe"], 744)
            self.assertEqual(summary["verification"]["unverified_reasons"], {"not_started": 744})
            self.assertEqual(summary["analysis"]["confirmation"]["verdict"], "not_scheduled")
            self.assertTrue(all(s["outcome"] == "U" for s in summary["original_games"]))
            self.assertEqual(list((run/"games").iterdir()), [])
            self.assertFalse((run/"production-stop.json").exists())
            with patch("kyu_joint_runtime.unit_fields", return_value={**state, "MainPID": "123"}):
                with self.assertRaisesRegex((RuntimeError,ValueError), "service|worker"):
                    summarize(run,pin,run/"bad.json")
