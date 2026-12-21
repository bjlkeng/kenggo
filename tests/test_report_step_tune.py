from copy import deepcopy
import unittest

from test_step_tune import d, equal, fixture, ladder
import report_step_tune as report


class PairedStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = fixture()
        cls.ladder = ladder("step1")
        cls.slots = d.stage_slots(cls.design, "confirm", cls.ladder)
        cls.rows = equal(cls.slots)
        scores = {"6k": (60, 60), "4k": (60, 60), "7k-6k": (90, 75), "6k-5k": (66, 75),
                  "5k-4k": (87, 75), "4k-3k": (66, 75)}
        for row, s in zip(cls.rows, cls.slots):
            cutoff = scores[s["edge"]][s["method"] == "locked"]
            row["outcome"] = "W" if s["opening"] % 120 < cutoff else "L"
        cls.analysis = report.compare(cls.design, cls.ladder, cls.slots, cls.rows, draws=800)

    def test_common_opening_draws_keep_all_four_repeats_and_colors(self):
        a = self.analysis
        self.assertEqual(list(a["groups"].values()), [60, 60])
        self.assertTrue(all(c["pairs"] == 480 for c in a["cells"]))
        cell = a["cells"][0]
        self.assertEqual(cell["incumbent"]["counts"]["W"], 480)
        self.assertEqual(cell["locked"]["by_color"]["W"]["N"], 480)
        self.assertLess(cell["locked"]["score"]["interval95"][0], .44)
        self.assertEqual(cell["score_change"]["bounds"], [0, 0])
        self.assertEqual(cell["score_change"]["methods"], ["hoeffding"] * 2)
        self.assertAlmostEqual(a["steps"]["6k"]["reduction"]["bounds"][0], .2)
        self.assertAlmostEqual(a["steps"]["4k"]["reduction"]["bounds"][0], .175)
        self.assertEqual(a["steps"]["4k"]["locked"]["bounds"], [0, 0])
        self.assertEqual(report.decide(a, True, 0)["change"], ["6k", "4k"])

    def test_either_level_can_fail_on_uncertainty_or_spillover(self):
        a = deepcopy(self.analysis)
        a["steps"]["6k"]["reduction"]["interval95"][0] = 0
        self.assertEqual(report.decide(a, True, 0)["change"], ["4k"])
        for index in (1, 4, 5):
            a = deepcopy(self.analysis)
            a["cells"][index]["locked"]["score"]["bounds"][1] = .701
            self.assertEqual(report.decide(a, True, 0)["change"], ["6k"])
        for i in (0, 2, 3):
            a = deepcopy(self.analysis)
            a["cells"][i]["incumbent"]["counts"]["verified"] = 911
            self.assertEqual(report.decide(a, True, 0)["change"], ["4k"])

    def test_direction_and_minimum_size_are_separate(self):
        a = deepcopy(self.analysis)
        a["cells"][2]["locked"]["score"]["bounds"] = [.65, .65]
        a["cells"][2]["incumbent"]["score"]["bounds"] = [.64, .65]
        a["steps"]["4k"]["worst_size_drop"] = .0199
        self.assertEqual(report.decide(a, True, 0)["change"], [])

    def test_stopped_or_conflicting_run_keeps_default(self):
        for args in ((None, False, 0), (self.analysis, False, 0), (self.analysis, True, 1)):
            self.assertEqual(report.decide(*args)["change"], [])

    def test_unresolved_kept_and_bad_order_rejected(self):
        rows = list(self.rows)
        rows[0] = dict(rows[0], outcome="U", verified=False, reason="not_started")
        analysis = report.compare(self.design, self.ladder, self.slots, rows, draws=10)
        s = self.slots[0]
        cell = next(c for c in analysis["cells"] if c["edge"] == s["edge"])[s["method"]]
        self.assertEqual(cell["counts"]["U"], 1)
        self.assertEqual(cell["unresolved_reasons"], {"not_started": 1})
        self.assertAlmostEqual(cell["score"]["bounds"][1] - cell["score"]["bounds"][0], 1 / 960)
        with self.assertRaises(ValueError):
            report.compare(self.design, self.ladder, self.slots, rows[::-1], draws=10)
        with self.assertRaises(ValueError):
            report.compare(self.design, self.ladder, self.slots[:-1], rows[:-1], draws=10)
