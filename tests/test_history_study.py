"""History-study control, exposure and exploratory decision contracts."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kenggo import history_study as study
from kenggo.checkpoints import json_bytes, save_json
from kenggo.continuation_data import reference
from kenggo.history_jobs import directions, PRIMARY
from kenggo.progressive_training import StopStudy
import test_policy_study as fixtures


class HistoryStudyTests(unittest.TestCase):
    def run_training(self, root, **options):
        with patch.object(fixtures, "policy", study):
            fake = fixtures.FakeStudy(root, **options)
            examples = Path(root) / "fitting.json"
            examples.write_bytes(json_bytes({"counts": {"train": {"examples": 3999997}}}))
            with patch.object(study, "dataset_inputs", return_value={"examples": reference(examples)}):
                study.train(fake, {"history_training": {"path": "same-history", "sha256": "a" * 64},
                                   "train_monitor": {}, "epoch_validation": {}})
            return fake

    def test_common_parent_sample_optimizer_and_rotating_exposure(self):
        with tempfile.TemporaryDirectory() as root:
            fake = self.run_training(root, rounds=2)
            ids = [trial["id"] for trial in study.TRIALS]
            self.assertEqual([config["arm"] for _, config in fake.calls[:4]], ids)
            self.assertEqual([config["arm"] for _, config in fake.calls[4:8]], ids[1:] + ids[:1])
            for _, config in fake.calls:
                params = config["parameters"]
                self.assertEqual(params["model"]["history_input"], 64)
                self.assertEqual(params["model"]["history"], int(config["arm"].split("-")[1]))
                self.assertEqual(params["learning_rate"], 0.0003)
                self.assertEqual(params["value_loss_weight"], 0)
                self.assertEqual(config["inputs"]["history_training"]["path"], "same-history")
            common = study.common_round(fake.state["trials"])
            self.assertEqual(common["round"], 2)
            self.assertEqual(set(common["checkpoints"]), set(ids))

    def test_budget_does_not_start_half_a_cycle(self):
        with tempfile.TemporaryDirectory() as root:
            fake = self.run_training(root, budget_cycles=2)
            self.assertEqual(len(fake.calls), 8)
            self.assertEqual(study.common_round(fake.state["trials"])["round"], 1)
            self.assertTrue(all(t["stop_reason"] == "shared_budget" for t in fake.state["trials"]))

    def test_interruption_keeps_common_round_and_never_retries(self):
        with tempfile.TemporaryDirectory() as root:
            fake = self.run_training(root, fail="history-32-epoch01")
            self.assertEqual(len(fake.calls), 6)
            self.assertTrue(fake.state["training_interrupted"])
            self.assertEqual(study.common_round(fake.state["trials"])["round"], 0)
            self.assertEqual([name for name, _ in fake.calls].count("history-32-epoch01"), 1)

    def test_plan_rejects_new_allowance_or_changed_windows_before_reading_data(self):
        plan = json.loads(Path("configs/e3_history_v1.json").read_text())
        for kind in ("output", "trial", "wall", "seed"):
            changed = deepcopy(plan)
            if kind == "output":
                changed["parameters"]["output"] += "-retry"
            elif kind == "trial":
                changed["parameters"]["trials"][1]["history"] = 16
            elif kind == "wall":
                changed["parameters"]["limits"]["wall_seconds"] += 1
            else:
                changed["seed"] += 1
            with patch.object(study, "reference", side_effect=AssertionError("unexpected data access")):
                with self.assertRaisesRegex(ValueError, "frozen inputs"):
                    study.validate_plan(changed)

    def test_incomplete_initial_cycle_cannot_select_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(StopStudy):
                self.run_training(root, fail="history-8-epoch00")

    def test_launch_records_identity_deadline_and_cannot_reset_existing_directory(self):
        with tempfile.TemporaryDirectory() as root:
            plan = json.loads(Path("configs/e3_history_v1.json").read_text())
            output = Path(root) / "study"
            plan["parameters"]["output"] = str(output)
            filename = Path(root) / "plan.json"
            save_json(filename, plan)
            with patch.object(study, "validate_plan"):
                active = study.HistoryStudy(plan, reference(filename), output)
                with self.assertRaises(FileExistsError):
                    study.HistoryStudy(plan, reference(filename), output)
            self.assertEqual((active.deadline - active.launch).total_seconds(), 259200)
            self.assertEqual((active.deadline - active.production_end).total_seconds(), 28800)
            session = json.loads((output / "session.json").read_text())
            self.assertGreater(session["controller_identity"]["startticks"], 0)
            active.finish("fixture", "No production ran")


def metric(point, interval):
    return {"status": "available", "estimate": {"value": point},
            "uncertainty": {"status": "available", "interval95": interval}}


def comparison():
    metrics = {"top1": metric(0.01, [0.003, 0.017]), "nll": metric(-0.02, [-0.04, 0.0])}
    return {"matched_round": 8, "comparisons": {trial["id"]: {"against_baseline": {
        PRIMARY: {"metrics": deepcopy(metrics)}, "population_development_komi1": {"metrics": deepcopy(metrics)}}}
        for trial in study.TRIALS}}


class HistoryDirectionTests(unittest.TestCase):
    def test_directions_worker_completes_through_the_actual_stage_contract(self):
        from kenggo import progressive_training
        from test_progressive_training import Fixture, LocalExperiment
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            fixture = Fixture(root)
            plan = json.loads(Path("configs/e3_history_v1.json").read_text())
            plan["parameters"]["output"] = str(root / "study")
            plan["parameters"]["base_inputs"] = fixture.base
            filename = root / "history-plan.json"
            save_json(filename, plan)
            with patch.object(study, "validate_plan"):
                active = study.HistoryStudy(plan, reference(filename), root / "study")
            paired = fixture.save("paired.json", comparison())
            config = active.config(purpose="history-directions", arm="shared",
                inputs={"selected": paired, "matched": paired}, parameters={})
            try:
                with patch.object(progressive_training, "Experiment", LocalExperiment):
                    stage, summary = active.stage("directions", config, wall=300, cpu=120,
                                                   output_bytes=16 * 1024**2, final=True)
                self.assertEqual(stage["status"], "completed")
                self.assertEqual(summary["status"], "completed")
                self.assertEqual(summary["directions"]["history-8"]["status"], "promising_for_confirmation")
                self.assertFalse(active.state.get("failed_attempts"))
            finally:
                active.finish("fixture", "Synthetic stage check; no production data or GPU")

    def test_both_selected_and_equal_update_evidence_are_required(self):
        selected, matched = comparison(), comparison()
        result = directions(selected, matched)
        self.assertEqual(result["directions"]["history-8"]["status"], "promising_for_confirmation")
        matched["comparisons"]["history-8"]["against_baseline"][PRIMARY]["metrics"]["top1"] = metric(0.004, [0.001, 0.007])
        self.assertEqual(directions(selected, matched)["directions"]["history-8"]["status"], "not_established")

    def test_uncertainty_regressions_and_initial_evaluation_cannot_promote(self):
        for kind in ("unsupported", "regression", "initial"):
            selected, matched = comparison(), comparison()
            target = matched["comparisons"]["history-32"]["against_baseline"]
            if kind == "unsupported":
                target[PRIMARY]["metrics"]["top1"]["uncertainty"]["status"] = "unavailable"
            elif kind == "regression":
                target["population_development_komi1"]["metrics"]["nll"] = metric(0.04, [0.03, 0.05])
            else:
                matched["matched_round"] = 0
            result = directions(selected, matched)
            self.assertFalse(result["promotion"])
            self.assertTrue(result["selection_unchanged"])
            self.assertEqual(result["directions"]["history-32"]["status"], "not_established")


if __name__ == "__main__":
    unittest.main()
