from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import confirm_12k_study as study
from kenggo.rank_gap_study import CONFIRM, SIX, placement_for, study_for
from kyu_joint_schedule import CONFIG, digest, recipe
from kyu_selfplay_openings import SCOPES
import report_confirm_12k as report
import run_scratch_light as runner


def fixture():
    config = study.read(CONFIG)
    base = {r: {"incumbent": recipe("direct_light", r, config, {})} for r in study.RANKS}
    prior = {"recipes": study.fine.recipes({"recipes": base})}
    menu = study.recipes(prior, {"12k": "step3", "11k": "incumbent"})
    deck = [{"opening": n + 1, "cohort": SCOPES[n % 2], "actions": list(range(8)), "d4_sha256": digest(n)}
            for n in range(study.PAIRS)]
    return {"openings": deck, "recipes": menu}


def outcomes(slots):
    cutoffs = {"incumbent": {"sl": 150, "self": 500}, "locked": {"sl": 300, "self": 345}}
    return [{"id": s["id"], "reason": "fixture", "verified": True,
             "outcome": "W" if s["opening"] <= cutoffs[s["method"]][s["panel"]] else "L"} for s in slots]


class Confirm12kTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = fixture()
        cls.slots = study.stage_slots(cls.design)
        cls.rows = outcomes(cls.slots)
        cls.analysis = report.compare(cls.slots, cls.rows, draws=500)

    def test_only_12k_changes_on_six_cpus(self):
        run = Path(CONFIRM.name)
        self.assertEqual((study_for(run), placement_for(run), runner.protocol(run)), (CONFIRM, SIX, study))
        a, b = self.design["recipes"].values()
        self.assertEqual([r for r in a if a[r] != b[r]], ["12k"])
        self.assertEqual(b["12k"], [["raw", 150], ["greedy", 750], ["direct5", 100]])
        self.assertEqual(a["12k"], [["raw", 150], ["greedy", 850]])
        self.assertEqual(b["11k"], [["raw", 120], ["greedy", 824], ["direct5", 56]])
        calls = []
        reason = study.play_stages(run, None, {}, self.design, self.slots,
                                   lambda stage, slots: calls.append((stage, len(slots))), None)
        self.assertEqual((calls, reason), ([("confirm", 4800)], "schedule_finished"))

    def test_slot_balance_and_seed_matching(self):
        counts, seeds = Counter(), Counter()
        for s in self.slots:
            counts[s["panel"], s["method"], s["stronger_color"], s["cohort"]] += 1
            seeds.update(s["seeds"].values())
            color = s["stronger_color"]
            self.assertEqual(s["stronger"], "12k" if s["panel"] == "sl" else "11k")
            self.assertEqual(len(s["opening_actions"]), 0 if s["panel"] == "sl" else 8)
            for side, rule in s["recipes"].items():
                expected = self.design["recipes"][s["method"]][s["ranks"][side]]
                self.assertEqual(rule, None if s["panel"] == "sl" and side != color else expected)
        self.assertEqual(Counter(counts.values()), {300: 16})
        self.assertEqual(Counter(seeds.values()), {2: 4800})
        self.assertEqual(len(study.schedule_record(self.slots, "pin")["slots"]), 4800)

    def test_both_improvements_required(self):
        sl, adjacent = self.analysis["cells"]
        self.assertEqual(sl["incumbent"]["score"]["bounds"], [.25, .25])
        self.assertEqual(sl["locked"]["score"]["bounds"], [.5, .5])
        self.assertAlmostEqual(adjacent["target"], .5739333049487956)
        self.assertAlmostEqual(adjacent["locked"]["score"]["bounds"][0], 345/600)
        self.assertEqual(report.decide(self.analysis, 4800, True, 0)["recommendation"], "locked")
        for index in (0, 1):
            analysis = deepcopy(self.analysis)
            analysis["cells"][index]["improvement"]["interval95"][0] = 0
            self.assertEqual(report.decide(analysis, 4800, True, 0)["recommendation"], "incumbent")
            analysis = deepcopy(self.analysis)
            analysis["cells"][index]["locked"]["error_bounds"][1] = .051
            self.assertEqual(report.decide(analysis, 4800, True, 0)["recommendation"], "incumbent")

    def test_partial_conflict_and_quality_fail_closed(self):
        for args in ((4799, True, 0), (4800, False, 0), (4800, True, 1)):
            self.assertEqual(report.decide(self.analysis, *args)["recommendation"], "incumbent")
        for field, limit, failure in (("verified", 1140, 1139), ("U", 240, 241)):
            analysis = deepcopy(self.analysis)
            counts = analysis["cells"][0]["incumbent"]["counts"]
            counts[field] = limit
            self.assertEqual(report.decide(analysis, 4800, True, 0)["recommendation"], "locked")
            counts[field] = failure
            self.assertEqual(report.decide(analysis, 4800, True, 0)["recommendation"], "incumbent")

    def test_unplayed_and_draws_stay_in_denominator(self):
        rows = [{**r, "verified": False, "outcome": "U", "reason": "unplayed"} for r in self.rows]
        rows[0] = {**rows[0], "outcome": "D", "verified": True, "reason": "draw"}
        result = report.compare(self.slots, rows, draws=20)
        cell = next(c for c in result["cells"] if c["panel"] == self.slots[0]["panel"])
        data = cell[self.slots[0]["method"]]
        self.assertEqual(data["score"]["bounds"], [.5 / 1200, 1199.5 / 1200])
        self.assertEqual(data["unresolved_reasons"], {"unplayed": 1199})
        self.assertLess(cell["improvement"]["interval95"][0], 0)
        self.assertEqual(report.decide(result, 1, False, 0)["recommendation"], "incumbent")

    def test_mismatched_seeds_bad_replay_and_missing_pairs_rejected(self):
        slot = self.slots[0]
        changed = {**slot, "seeds": {**slot["seeds"], "B": 0}}
        with self.assertRaisesRegex(ValueError, "player seeds"):
            report.compare([changed, *self.slots[1:]], self.rows, draws=20)
        with self.assertRaises(ValueError):
            report.compare(self.slots, [{**self.rows[0], "verified": False}, *self.rows[1:]], draws=20)
        with self.assertRaises(ValueError):
            report.compare(self.slots[:-1], self.rows[:-1], draws=20)
