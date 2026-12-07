import json
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from joint_continuation.run import Continuation, confirmation_cost, gpu_users, protect_attempts


class ContinuedStudyTests(unittest.TestCase):
    def test_confirmation_sizing_keeps_idle_time_and_both_controls(self):
        cfg = {"controls": ["raw", "legacy"], "confirm_pairs": [2, 4, 8], "cost_safety_factor": 1.3}
        gate = {"elapsed_s": 100.0, "monotonic_s": 150.0, "boot_id": "boot"}
        lock = {"selected": "light", "screen_pairs": 2, "monotonic_s": 450.0, "boot_id": "boot"}
        # Two thirds of the original worker time belonged to the three finalists.
        slots = [{"id": m, "method": m} for m in ("raw", "legacy", "light", "fourth")]
        rows = {s["id"]: {"worker_wall_s": t, "verified": True, "placement_ok": True}
                for s, t in zip(slots, (10, 20, 10, 20), strict=True)}
        result = confirmation_cost(cfg, slots, rows, gate, lock, 750)
        self.assertEqual(result["methods"], ["raw", "legacy", "light"])
        self.assertEqual(result["screen_elapsed_s"], 400.0)
        self.assertAlmostEqual(result["weighted_s_per_pair"], 400/3)
        self.assertEqual(result["pairs"], 4)
        lock["selected"] = None
        self.assertEqual(confirmation_cost(cfg, slots, rows, gate, lock, 750)["methods"], ["raw", "legacy"])
        lock["boot_id"] = "new boot"
        with self.assertRaises(ValueError):
            confirmation_cost(cfg, slots, rows, gate, lock, 750)

    def test_either_generation_protects_an_attempt_without_a_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            parent, run = (Path(directory) / name for name in ("original", "continuation"))
            for p in (parent, run):
                (p / "games").mkdir(parents=True)
            batch = [{"id": "unique-A"}, {"id": "unique-B"}]
            protect_attempts(parent, run, batch)
            for p in (parent, run):
                attempt = p / "games" / "unique-B"
                attempt.mkdir()
                with self.assertRaisesRegex(ValueError, "attempt"):
                    protect_attempts(parent, run, batch)
                attempt.rmdir()

    def test_gpu_sampler_distinguishes_own_descendants_from_other_jobs(self):
        unit = "/user.slice/joint.service"
        output = CompletedProcess([], 0, "3\n4\n5\n6\n7\n", "")
        cgroups = ["0::" + unit, "0::" + unit + "/nested", "0::" + unit + "-other",
                   PermissionError(), FileNotFoundError()]
        with patch("joint_continuation.run.subprocess.run", return_value=output), \
                patch.object(Path, "read_text", side_effect=cgroups):
            self.assertEqual(gpu_users(unit), {"own_compute_pids": [3, 4], "other_compute_pids": [5, 6]})

    def test_confirmation_uses_the_full_screen_and_is_admitted_after_both_locks(self):
        with tempfile.TemporaryDirectory() as temp:
            parent, run = [Path(temp) / name for name in ("old", "new")]
            (parent / "publication").mkdir(parents=True)
            run.mkdir()
            (parent / "publication/summary-v1.json").write_text("{}")
            (run / "remainder.json").write_text("{}")
            (parent / "cost-checkpoint.json").write_text(json.dumps({
                "screen_pairs_total": 2, "elapsed_s": 2, "monotonic_s": 20, "boot_id": "same"}))
            subject = Continuation.__new__(Continuation)
            subject.parent, subject.run, subject.pin, subject.invocation = parent, run, "pin", "new"
            subject.config = {"candidate_order": ["challenger"], "controls": ["raw", "legacy"],
                              "confirm_pairs": [2], "cost_safety_factor": 1.3}
            subject.frozen, subject.block = {"protocol": subject.config}, 1
            subject.screen = [{"id": "old", "method": "raw"}, {"id": "new", "method": "challenger"}]
            subject.remaining = subject.screen[1:]
            rows = {s["id"]: {"verified": True, "placement_ok": True, "worker_wall_s": 1} for s in subject.screen}
            subject.old_rows = {"old": rows["old"]}
            subject.window, subject.monitor = Mock(), Mock()
            subject.window.left.return_value = 100
            subject.stamp = Mock(return_value={"boot_id": "same", "monotonic_s": 24, "freeze_sha256": "pin"})
            subject.progress, subject.stop = Mock(), Mock()
            subject.play = Mock(return_value=True)

            def admit(directory, freeze, pin, name, spec):
                lock = json.loads((directory / "selection.json").read_bytes())
                budget = json.loads((directory / "confirmation-budget.json").read_bytes())
                self.assertEqual(lock["selected"], "challenger")
                self.assertEqual((spec["methods"], spec["pairs"]), (budget["methods"], budget["pairs"]))
                return [{"id": "fresh", "stage": "confirm"}]

            with patch("joint_continuation.run.warm_policy"), \
                    patch("joint_continuation.evidence.continued_rows", return_value=(subject.screen, rows)), \
                    patch("kyu_joint_statistics.select_method", return_value={"selected": "challenger"}) as select, \
                    patch("kyu_joint_evidence.admit", side_effect=admit):
                subject.execute()
            select.assert_called_once_with(subject.screen, rows, ["challenger"])
            self.assertEqual(subject.play.call_args_list[0].args[:3], ("screen", subject.screen, {"new"}))
            self.assertEqual(subject.play.call_args_list[1].args[:2], ("confirm", [{"id": "fresh", "stage": "confirm"}]))
            subject.stop.assert_called_once_with("schedule_finished")
