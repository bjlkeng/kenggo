import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kenggo import own_rank_review as review
from kenggo.continuation_data import reference


class OwnRankReviewTests(unittest.TestCase):
    def setUp(self):
        self.summary = {"schema": "e2_own_rank_study_v1", "status": "completed",
            "trials": [{"id": "target-rank-16"}], "assessments": {"target-rank-16": "assessment"}}
        self.details = {"selected": {"sha256": "selected", "config": "config"},
            "selected_round": 1, "selected_sampler_step": 7813, "committed_epochs": 2,
            "completed_updates": 15626}
        self.training = {"validation_metrics": [
            {"round": 0, "validation": {"nll": 2.0}},
            {"round": 1, "validation": {"nll": 1.8}},
            {"round": 2, "validation": {"nll": 1.9}}]}
        self.documents = {"config": {"parameters": {"model": copy.deepcopy(review.MODEL)}},
            "assessment": {"checkpoint": {"sha256": "selected"}, "reports": {}}}

    def learn(self):
        def read(ref):
            return self.summary if isinstance(ref, dict) else self.documents[ref]
        with patch.object(review, "read", side_effect=read), patch.object(
                review, "_trial", return_value=(self.details, self.training)):
            return review.learning_data({"path": "summary", "sha256": "summary-hash"})

    def test_target_only_lineage_and_separate_measurements_are_retained(self):
        result = self.learn()
        self.assertEqual(result["training"], {"target-rank-16": self.training})
        self.assertIn("both-rank training", " ".join(result["notes"]))
        self.assertIn("unmatched historical", " ".join(result["notes"]))

    def test_old_study_or_two_rank_checkpoint_cannot_be_relabelled(self):
        self.summary["schema"] = "e3_history16_study_v1"
        with self.assertRaisesRegex(ValueError, "target-rank study"):
            self.learn()
        self.summary["schema"] = "e2_own_rank_study_v1"
        self.documents["config"]["parameters"]["model"]["target_rank_only"] = False
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.learn()

    def test_initial_best_and_late_tie_cannot_admit_worse_training(self):
        for initial in (1.7, 1.8):
            with self.subTest(initial=initial):
                self.training["validation_metrics"][0]["validation"]["nll"] = initial
                with self.assertRaisesRegex(ValueError, "minimize stopping NLL"):
                    self.learn()

    def test_assessment_must_use_selected_checkpoint(self):
        self.documents["assessment"]["checkpoint"]["sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "Assessment"):
            self.learn()

    def test_new_presentation_keeps_all_game_denominator_and_source_sealed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = {"bundle_id": "fixture", "training": {}, "evaluations": {},
                "ranks": {"1k": {"examples": {"W": None, "L": "b", "U": "a"},
                    "statistics": {"counts": {"N": 3, "W": 0, "L": 2, "U": 1}},
                    "games": [{"id": "a"}, {"id": "b"}, {"id": "c"}], "evidence": []}}, "probe": {}}
            original = root / "original.html"
            original.write_text('<script id="expanded-data" type="application/json">' + json.dumps(data) + '</script>')
            ref = reference(original)
            original.with_suffix(".manifest.json").write_text(json.dumps({"schema": "own_rank_review_v1", "page": ref}))
            with patch.object(review, "HISTORY", None):
                output = review.refresh(ref, root / "compact.html", compact=True)
                compact, page = review.read_review(output)
                self.assertEqual(compact["ranks"]["1k"]["statistics"], data["ranks"]["1k"]["statistics"])
                self.assertEqual(compact["ranks"]["1k"]["games"], [{"id": "a"}, {"id": "b"}])
                self.assertIsNone(compact["ranks"]["1k"]["examples"]["W"])
                self.assertNotIn("<body", page)
                self.assertEqual(reference(original), ref)
                with self.assertRaisesRegex(ValueError, "unused"):
                    review.refresh(ref, root / "compact.html", compact=True)


if __name__ == "__main__":
    unittest.main()
