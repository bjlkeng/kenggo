"""History review keeps fixed samples, equal-update comparisons and old pages."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from kenggo import learning_review, policy_review
from kenggo.continuation_data import read
from test_policy_review import fixture, saved


def history_fixture(root):
    summary = read(fixture(root))
    summary.update(schema="e3_history_study_v1", selected_trial_id="history-8", matched_round=1,
                   costs_scope="through comparison; final summary includes publication")
    for trial, history in zip(summary["trials"], (0, 8)):
        trial.update(id=f"history-{history}", parameters={"history": history,
                     "learning_rate": .0003, "weight_decay": 0})
        for index, attempt in enumerate(trial["training"]):
            stage = attempt["stage"]
            worker = read(stage["summary"])
            worker.update(model_parameter_count=1000 + 10 * history,
                          history_parameter_count=10 * history, history_window=history, history_input=64)
            stage["summary"] = saved(root, f"history-{history}-worker-{index}", worker)
            stage.setdefault("job", {})["costs"] = {"cpu_seconds": 10 + index, "wall_seconds": 20 + index}
    assessment = summary["assessments"]["small-rate"]
    summary["assessments"] = {"parent": assessment, "history-8": assessment}
    summary["matched_assessments"] = {"history-0": assessment, "history-8": assessment}
    summary["matched_selection"] = saved(root, "matched-selection", {"round": 1})
    comparison = read(summary["comparison"])
    comparison.update(schema="e3_history_comparison_v1", selected_trial_id="history-8",
                      baseline_trial_id="history-0")
    comparison["comparisons"]["history-8"] = comparison["comparisons"].pop("small-rate")
    comparison["criteria"] = {"primary": "validation_development_komi13", "top1_point_minimum": .005}
    summary["comparison"] = saved(root, "history-comparison", comparison)
    summary["matched_comparison"] = saved(root, "matched-comparison", {**comparison, "matched_round": 1})
    summary["directions"] = saved(root, "directions", {"schema": "e3_history_directions_v1",
        "criteria": comparison["criteria"], "directions": {"history-8": {
            "status": "promising_for_confirmation", "reasons": ["Saved fixture outcome"]}},
        "promotion": False, "selection_unchanged": True})
    preparation = read(summary["preparation"])
    preparation.update(schema="history_preparation_v1", history_length=64,
                       base_preparation=summary["preparation"])
    for name in ("train_monitor", "epoch_validation"):
        base_ref = preparation[name]
        base = read(base_ref)
        sidecar = saved(root, name + "-sidecar", {"version": "history_sidecar_v1", "base": base_ref})
        preparation[name] = saved(root, name + "-wrapper", {**base,
            "version": "history_diagnostic_v1", "base": base_ref, "history_sidecar": sidecar,
            "history_length": 64, "fixture_only": True})
    summary["preparation"] = saved(root, "history-preparation", preparation)
    return saved(root, "history-study", summary)


class HistoryReviewTests(unittest.TestCase):
    def test_history_page_names_the_study_and_preserves_both_comparison_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = history_fixture(root)
            result = policy_review.export(summary, root / "history-review.html")
            data, page = learning_review.read_review(result)
            self.assertEqual(data["bead"], "kenggo-kv3.1")
            self.assertIn("Testing 0, 8, 32 and 64 prior moves", page)
            self.assertIn("E3 · Human move prediction", page)
            self.assertIn("Common completed interval: 1", page)
            self.assertIn("Saved fixture outcome", page)
            self.assertIn("Promising for three-seed confirmation: history-8", page)
            self.assertIn("top1_point_minimum", page)
            self.assertIn("recorded training amounts and costs", page)
            self.assertIn("Model parameters: 1,080 total; 80 added for history", page)
            self.assertIn("not stacked past boards", page)
            self.assertIn("Three-seed confirmation is required before promotion", page)
            self.assertIn("E2 readiness remains a separate decision", page)
            self.assertIn('id="learning-review"', page)
            self.assertIn('id="lr-agreement-chart"', page)
            self.assertIn("Earlier model; different sample.", page)
            self.assertIn("Cost scope:</strong> through comparison", page)
            self.assertNotIn("kenggo-ydo.19", page)
            self.assertNotIn("larger fixed stopping-validation sample", page)
            self.assertNotIn("raw-position-", page)
            evaluation = learning_review.build(data)["runs"][0]["evaluations"]["validation_development_komi13"]
            self.assertIn("history-8", evaluation)
            self.assertIn("history-8 · matched interval 1", evaluation)
            self.assertEqual(evaluation["history-8 · matched interval 1"]["review_scope"]["excluded_rows"], 2)
            self.assertEqual(data["comparison"]["comparisons"], data["matched_comparison"]["comparisons"])
            self.assertEqual(data["trials"][1]["worker_costs"]["cpu_seconds"], 33)
            self.assertEqual(data["trials"][1]["worker_costs"]["wall_seconds"], 63)

    def test_history_diagnostics_preserve_pinned_base_counts_and_sidecar_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = history_fixture(root)
            original = read(read(read(summary)["preparation"])["base_preparation"])
            data = policy_review.readout(summary)
            diagnostic = data["preparation"]["diagnostics"]["epoch_validation"]
            self.assertEqual(diagnostic["rows"], 14)
            self.assertEqual(diagnostic["base"], original["epoch_validation"])
            self.assertEqual(diagnostic["history_length"], 64)
            self.assertEqual(read(diagnostic["history_sidecar"])["base"], diagnostic["base"])
            changed = read(summary)
            prep = read(changed["preparation"])
            wrapper = read(prep["epoch_validation"])
            wrapper["rows"] = wrapper["rows"][:-1]
            prep["epoch_validation"] = saved(root, "changed-wrapper", wrapper)
            changed["preparation"] = saved(root, "changed-preparation", prep)
            with self.assertRaisesRegex(ValueError, "base sample or scope"):
                policy_review.readout(saved(root, "changed-study", changed))

    def test_unrecorded_history_results_stay_unavailable_and_old_pages_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = read(history_fixture(root))
            for key in ("directions", "comparison", "matched_comparison", "matched_assessments", "matched_round"):
                summary.pop(key)
            summary.update(trials=[], assessments={}, status="failed", reason="Preparation failed")
            ref = saved(root, "failed-history", summary)
            page_ref = policy_review.export(ref, root / "failure.html", history_path=None)
            _, page = learning_review.read_review(page_ref)
            self.assertIn("No completed direction assessment is recorded", page)
            self.assertIn("Common completed interval: Not recorded", page)
            self.assertIn("No new training updates are recorded", page)
            with self.assertRaises(FileExistsError):
                policy_review.export(ref, root / "failure.html", history_path=None)
            self.assertEqual((root / "failure.html").read_text(), page)

    def test_changed_history_base_or_sidecar_pin_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ref = history_fixture(root)
            wrapper = read(read(read(ref)["preparation"])["train_monitor"])
            target = Path(wrapper["history_sidecar"]["path"])
            target.write_text("{}")
            with self.assertRaises(ValueError):
                policy_review.readout(ref)

    def test_direction_text_is_escaped_without_changing_saved_outcome(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = read(history_fixture(root))
            directions = deepcopy(read(summary["directions"]))
            directions["directions"]["history-8"]["reasons"] = ['</script><img src=x onerror="alert(1)">']
            summary["directions"] = saved(root, "escaped-directions", directions)
            ref = saved(root, "escaped-history", summary)
            page_ref = policy_review.export(ref, root / "escaped.html", history_path=None)
            data, page = learning_review.read_review(page_ref)
            self.assertNotIn("<img src=x", page)
            self.assertEqual(data["directions"], directions)


if __name__ == "__main__":
    unittest.main()
