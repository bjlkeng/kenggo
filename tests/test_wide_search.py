from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kenggo.rank_gap_study import CONFIRM, FINE, SIX, TEN, WIDE, placement_for, study_for
from kyu_joint_schedule import digest
import kyu_joint_evidence
import run_scratch_light
from test_fine_search import fixture, results
import wide_search_design as d
import wide_search_study as study


def design_fixture():
    with patch.dict(d.fine.PAIRS, d.PAIRS):
        design = fixture()
    design["recipes"] = d.recipes(design)
    return design


class WideSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = design_fixture()
        cls.proposals = dict.fromkeys(d.RANKS, ["step2", "step8"])
        cls.locked = dict.fromkeys(d.RANKS, "step1")

    def test_exact_grid_and_preserved_search_component(self):
        prior = fixture()
        for rank, options in self.design["recipes"].items():
            self.assertEqual(options[d.BASE], prior["recipes"][rank][d.BASE])
            rates = set()
            for rule in options.values():
                weights = dict(rule)
                self.assertEqual(sum(weights.values()), 1000)
                self.assertGreater(min(weights.values()), 0)
                fixed = "direct5" if int(rank[:-1]) < 4 else "direct8"
                self.assertEqual(weights.get(fixed), dict(options[d.BASE]).get(fixed))
                rates.add((weights.get("raw", 0), weights.get("direct5", 0) + weights.get("direct8", 0)))
            self.assertEqual(len(rates), 9)
            self.assertEqual([len(set(col)) for col in zip(*rates)], [3, 3])
        self.assertEqual(self.design["recipes"]["12k"]["step1"], [["raw", 150], ["greedy", 770], ["direct5", 80]])
        self.assertEqual(self.design["recipes"]["1k"]["step8"], [["raw", 50], ["greedy", 50], ["direct8", 900]])

    def test_original_assignments_are_common_only_within_a_trial(self):
        used = set()
        for stage, choices, cells in (("screen", None, 999), ("refine", self.proposals, 135),
                                      ("confirm", self.locked, 46)):
            slots = d.stage_slots(self.design, stage, choices)
            counts = Counter((s["method"], s["edge"], s["cohort"], s["stronger_color"]) for s in slots)
            self.assertEqual(len(counts), 4 * cells)
            self.assertEqual(set(counts.values()), {d.PAIRS[stage] // 2})
            trials = {}
            for s in slots:
                k = s["edge"], s["opening"], s["stronger_color"]
                data = s["opening_actions"], s["seeds"]
                self.assertEqual(trials.setdefault(k, data), data)
            distinct = {seed for _, seeds in trials.values() for seed in seeds.values()}
            self.assertEqual(len(distinct), d.PAIRS[stage] * 92)
            self.assertTrue(used.isdisjoint(distinct))
            used.update(distinct)
            if choices:
                other = ["step1", "step3"] if stage == "refine" else d.BASE
                alt = d.stage_slots(self.design, stage, dict.fromkeys(d.RANKS, other))
                self.assertEqual(study.assignment_digest(slots), study.assignment_digest(alt))
                self.assertNotEqual(digest(slots), digest(alt))
        self.assertEqual(len(used), 23_000)

    def test_shortlist_and_confirmation_shapes_are_distinct(self):
        for value in (["step2", "step2"], [d.BASE, "step1"], ["step1", "step9"], "step1"):
            with self.assertRaises(ValueError):
                d.stage_slots(self.design, "refine", {**self.proposals, "5k": value})
        with self.assertRaises(ValueError):
            d.stage_slots(self.design, "confirm", self.proposals)

    def test_nonnegative_regression_refits_the_free_slope(self):
        q = Fraction
        rows = [(1, q(100), q(100), q(1, 4)), (1, q(100), q(0), q(1, 2))]
        self.assertEqual(d._slopes(rows), (q(1, 400), 0))
        self.assertEqual(d._slopes([(1, z, x, y) for _, x, z, y in rows]), (0, q(1, 400)))
        self.assertEqual(d._slopes([(1, x, z, -y) for _, x, z, y in rows]), (0, 0))
        self.assertEqual(d._slopes([(1, q(100), q(100), q(3, 10))]), (q(1, 1000), q(1, 1000)))

    def test_weaker_player_moves_the_two_predictors_in_reverse(self):
        def adjacent(arm, wins):
            return dict(panel="self", edge="12k-11k", strong_arm=d.BASE, weak_arm=arm, eligible=True,
                        counts=dict(N=20, W=wins, D=0, U=2), target=.5)
        cells = [adjacent(d.BASE, 12), adjacent("step1", 7), adjacent("step3", 9), adjacent("step4", 4)]
        costs = d.fit(cells, self.design["recipes"])
        self.assertGreater(cells[0]["slope_per_100_searches"], 0)
        self.assertLess(cells[0]["slope_per_100_samples"], 0)
        self.assertTrue(all(cost >= Fraction(1, 20) for cost in costs.values()))
        self.assertGreater(cells[0]["fitted_score"], cells[3]["fitted_score"])

    def test_no_selection_from_partial_data_and_no_reentry_after_screen_failure(self):
        with patch.dict(d.PAIRS, screen=1, refine=1), patch.dict(d.COUNTS, screen=1998, refine=270):
            small = design_fixture()
            slots = d.stage_slots(small, "screen")
            rows = results(slots)
            with self.assertRaises(ValueError):
                d.select(small, (slots, rows[:-1]))
            for s, r in zip(slots, rows, strict=True):
                if s["edge"] == "12k" and s["strong_arm"] != d.BASE:
                    r.update(verified=False, outcome="U")
            draft = d.select(small, (slots, rows))
            self.assertEqual(draft["ladder"]["12k"], ["step1", "step2"])
            extra = d.stage_slots(small, "refine", draft["ladder"])
            locked = d.select(small, (slots, rows), shortlist=draft["ladder"], refine=(extra, results(extra)))
            self.assertEqual(locked["ladder"]["12k"], d.BASE)
            for s, r in zip(slots, rows, strict=True):
                if s["edge"] == "12k":
                    r.update(verified=False, outcome="U")
            self.assertIsNone(d.select(small, (slots, rows))["ladder"])

    def test_ten_workers_are_specific_to_the_new_run(self):
        path = Path(WIDE.name)
        self.assertIs(study_for(path), WIDE)
        self.assertIs(run_scratch_light.protocol(path), study)
        self.assertIs(placement_for(path), TEN)
        self.assertTrue(TEN.matches({"CPUAffinity": "0-9", "CPUQuotaPerSecUSec": "10s"}))
        for old in (FINE, CONFIRM):
            self.assertIs(placement_for(Path(old.name)), SIX)
        slots = [{"id": str(i), "receipt_sha256": "pin"} for i in range(20)]
        batch = dict(worker_affinities=[list(TEN.cpus)] * 10, rows=slots, batch_histogram={"1": 20})
        with patch.object(kyu_joint_evidence, "ACTIVE", TEN):
            self.assertEqual(len(kyu_joint_evidence.signatures(batch, slots)), 20)
            batch["worker_affinities"].pop()
            with self.assertRaises(ValueError):
                kyu_joint_evidence.signatures(batch, slots)
