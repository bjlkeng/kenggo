import csv
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import report_wide_search as report
import test_report_fine_search as fine_tests
from test_fine_search import fixture
from test_report_scratch_light import save, training_history
import wide_search_study as study


class WideSearchReportTests(unittest.TestCase):
    def test_band_requires_both_endpoints_and_keeps_direction(self):
        cells = []
        for panel, edge, lo, hi in (("sl", "1k", .45, .55), ("sl", "2k", .56, .60),
                                    ("self", "3k-2k", .40, .44), ("self", "4k-3k", .40, .45)):
            record = {"score": {"bounds": [lo, hi]}, "error_bounds": [max(lo - .5, .5 - hi, 0), max(.5 - lo, hi - .5)]}
            cells.append({"panel": panel, "edge": edge, "target": .5, "incumbent": record, "locked": record})
        counts = report.observed_tolerance({"cells": cells})
        self.assertEqual(counts["locked"], {"all": 1, "sl": 1, "self": 0, "above": ["sl/2k"],
                                            "below": ["self/3k-2k"], "straddling": ["self/4k-3k"]})
        self.assertIsNone(report.observed_tolerance(None))

    def archive(self, **options):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.run = root / "run"
        self.output = self.run / "publication-v1"
        release, checkpoint = training_history(root)
        overall = {p: {m: {"bounds": [.04, .05]} for m in report.light.METHODS} for p in ("joint", "sl", "self")}
        prior = save(root / "prior.json", {"checkpoint": checkpoint, "decision": {}, "confirmation": {"overall": overall}})
        twelve = save(root / "12k.json", {"checkpoint": checkpoint, "decision": {}, "comparison": {"cells": []}})
        self.enterContext(patch.object(report.fine, "PRIOR", prior))
        self.enterContext(patch.multiple(report, FINE=prior, TWELVE=twelve))
        self.enterContext(patch.multiple(report.light, RELEASE=release, confirmation=partial(report.light.confirmation, draws=80)))
        pairs = {"screen": 1, "refine": 1, "confirm": 4}
        self.enterContext(patch.dict(study.choices.PAIRS, pairs))
        self.enterContext(patch.dict(study.STAGE_COUNTS, {"screen": 999 * 2, "refine": 135 * 2, "confirm": 46 * 8}))
        with patch.dict(fine_tests.study.choices.PAIRS, pairs):
            design = fixture()
        design["recipes"] = study.choices.recipes(design)
        with patch.object(fine_tests, "study", study), patch.object(fine_tests, "fixture", return_value=design):
            return fine_tests.archive(self.run, checkpoint, **options)

    def table(self, key):
        with (self.output / f"{key}.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_export_contains_both_shortlisted_rules_and_raw_and_fitted_scores(self):
        args = self.archive()
        manifest = report.paired.pinned(report.publish(*args))
        self.assertEqual(len(manifest["artifacts"]), 8)
        copy = report.paired.pinned(report.publish(*args, name="copy"))
        self.assertEqual(manifest["artifacts"], copy["artifacts"])
        for ref in manifest["artifacts"]:
            self.assertEqual(ref["sha256"], report.paired.fingerprint(self.output / ref["path"]))
        with self.assertRaises(FileExistsError):
            report.publish(*args)
        summary = study.read(self.output / "summary.json")
        self.assertEqual(summary["shortlist_ladder"], args[2]["ladder"])
        self.assertEqual(summary["locked_ladder"], args[3]["ladder"])
        self.assertEqual(summary["history"]["new_training_updates"], 0)
        self.assertEqual(summary["observed_tolerance"], report.observed_tolerance(summary["confirmation"]))
        for row in self.table("recipes"):
            rank = row["rank"]
            for key, arm in zip(("shortlist", "shortlist2"), args[2]["ladder"][rank], strict=True):
                self.assertEqual(row[key + "_arm"], arm)
                self.assertEqual(json.loads(row[key + "_recipe_per_1000"]), args[1]["recipes"][rank][arm])
        self.assertEqual([len(self.table(k)) for k in ("screen", "refine", "recipes", "matchups")], [999, 135, 12, 23])
        for row, cell in zip(self.table("refine"), args[3]["pooled_cells"], strict=True):
            self.assertEqual(row["N"], "2")
            self.assertEqual(row["fit_games_at_lock"], "4")
            for lever in ("searches", "samples"):
                key = "slope_per_100_" + lever
                self.assertEqual(float(row[key + "_at_lock"]), cell[key])
        html = (self.output / "review.html").read_text()
        for tag in ('id="learning-review"', "Training monitor", "Validation", "December 17", "five percentage points",
                    "All rates planned for screening", "0%, 8%, 10%"):
            self.assertIn(tag, html)
        self.assertEqual((self.output / "matched-scores.html").read_text().count('class="fill"'), 46)

    def test_rejects_another_checkpoint_in_saved_history(self):
        args = self.archive(partial_stage="screen")
        wrong = save(self.run.parent / "other.json", {"checkpoint": {"sha256": "other"}})
        with patch.object(report, "TWELVE", wrong), self.assertRaisesRegex(ValueError, "different checkpoint"):
            report.publish(*args)
        self.assertFalse(self.output.exists())

    def test_missing_and_disputed_outcomes_prevent_replacement(self):
        args = self.archive(partial_stage="confirm", conflicts=("refine",))
        report.publish(*args)
        summary = study.read(self.output / "summary.json")
        self.assertEqual(summary["decision"]["recommended"], "incumbent")
        self.assertEqual(summary["decision"]["replay_conflicts"], 1)
        changed, = [row for row in self.table("refine") if row["U"] == "1"]
        self.assertEqual(changed["U_at_lock"], "0")
        self.assertEqual(summary["confirm"]["U"], study.STAGE_COUNTS["confirm"] - 3)
        self.assertEqual(summary["observed_tolerance"]["locked"]["all"], 0)

    def test_absent_shortlist_and_confirmation_are_explicit(self):
        args = self.archive(partial_stage="screen")
        report.publish(*args)
        summary = study.read(self.output / "summary.json")
        self.assertIsNone(summary["observed_tolerance"])
        self.assertIsNone(summary["confirmation"])
        self.assertEqual(summary["decision"]["recommended"], "incumbent")
        self.assertTrue(all(not row["shortlist2_arm"] and not row["shortlist_arm"] for row in self.table("recipes")))
        self.assertFalse(self.table("matchups"))
