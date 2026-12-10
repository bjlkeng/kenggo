import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

from joint_continuation.resumed_run import ResumedContinuation
from joint_continuation.run import protect_attempts
from kyu_cross_rank_runtime import fingerprint


class ResumeWindowTests(unittest.TestCase):
    def test_partial_attempt_in_either_sealed_generation_blocks_dispatch(self):
        with tempfile.TemporaryDirectory() as folder:
            parent, previous, run = [Path(folder) / n for n in ("parent", "previous", "run")]
            for directory in (parent, previous, run):
                (directory / "games").mkdir(parents=True)
            slots = [{"id": "frozen-slot"}]
            for directory in (previous, parent, run):
                partial = directory / "games/frozen-slot"
                partial.mkdir()
                with self.assertRaisesRegex(ValueError, "second attempt"):
                    protect_attempts(parent, run, slots, previous)
                partial.rmdir()
            protect_attempts(parent, run, slots, previous)

    def test_new_window_keeps_prior_evidence_and_locks_before_fresh_dispatch(self):
        from joint_continuation.resumed_runtime import GAME_END

        with tempfile.TemporaryDirectory() as temp:
            parent, previous, run = [Path(temp) / n for n in ("first", "second", "third")]
            for p in (parent, previous, run):
                p.mkdir()
            (parent / "publication").mkdir()
            (parent / "publication/summary-v1.json").write_text("{}")
            (parent / "cost-checkpoint.json").write_text(json.dumps(
                {"screen_pairs_total": 2, "elapsed_s": 100, "monotonic_s": 200, "boot_id": "boot"}))
            (previous / "owner-stop-costs-v1.json").write_text('{"cpu": 123}')
            (previous / "owner-stop-before-20261207T183652564059Z.json").write_text('{"stopped": true}')
            (run / "window.json").write_text(json.dumps({"game_cutoff_utc": GAME_END}))
            (run / "remainder.json").write_text("{}")
            slots = [{"id": a, "method": b} for a, b in
                     (("one", "raw"), ("two", "legacy"), ("untouched", "challenger"))]
            rows = {s["id"]: {"verified": True, "placement_ok": True, "worker_wall_s": 1} for s in slots}
            cfg = {"game_cutoff_utc": "2026-12-09T13:35:00Z", "controls": ["raw", "legacy"],
                   "candidate_order": ["challenger"], "cost_safety_factor": 1.3, "confirm_pairs": [2,4]}
            evidence = Mock()
            evidence.baseline.return_value = ({"protocol": cfg}, slots, {k: rows[k] for k in ("one", "two")}, slots[2:])
            evidence.continued_rows.return_value = (slots, rows)
            monitor, window = Mock(), Mock()
            window.left.return_value = 1200
            with patch.object(ResumedContinuation, "evidence_module", return_value=evidence), \
                    patch("joint_continuation.run.Window", return_value=window) as make_window:
                subject = ResumedContinuation(parent, previous, run, "pin", {"invocation": "third"}, monitor)
                evidence.baseline.assert_called_once_with(parent, previous, run, "pin")
                make_window.assert_called_once_with("2026-12-12T15:37:00Z")
                subject.stamp = Mock(return_value={"boot_id":"boot", "monotonic_s":600, "invocation":"third"})
                subject.progress, subject.stop, subject.play = Mock(), Mock(), Mock(return_value=True)

                def admit(p, frozen, pin, name, spec):
                    selection = json.loads((p / "selection.json").read_bytes())
                    budget = json.loads((p / "confirmation-budget.json").read_bytes())
                    self.assertEqual(selection["original_screen_attempts"], 2)
                    self.assertEqual(selection["continued_screen_slots"], 1)
                    for record in (selection, budget):
                        self.assertEqual(record["previous_costs_sha256"], fingerprint(previous / "owner-stop-costs-v1.json"))
                        self.assertEqual(record["window_sha256"], fingerprint(run / "window.json"))
                    self.assertEqual(budget["selection_sha256"], fingerprint(p / "selection.json"))
                    self.assertEqual(budget["screen_elapsed_s"],500)
                    self.assertEqual(spec["methods"], ["raw", "legacy", "challenger"])
                    return [{"id":"new-seed", "stage":"confirm"}]

                with patch("joint_continuation.run.warm_policy"), \
                        patch("kyu_joint_statistics.select_method", return_value={"selected":"challenger"}) as select, \
                        patch("kyu_joint_evidence.admit", side_effect=admit):
                    subject.execute()
            evidence.continued_rows.assert_called_once_with(parent, previous, run, "pin")
            select.assert_called_once_with(slots, rows, ["challenger"])
            self.assertEqual(subject.play.call_args_list[0].args[:3], ("screen", slots, {"untouched"}))
            self.assertEqual(subject.play.call_args_list[1].args[1], [{"id":"new-seed", "stage":"confirm"}])
            subject.stop.assert_called_once_with("schedule_finished")
