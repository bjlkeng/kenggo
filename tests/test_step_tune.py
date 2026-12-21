from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kenggo.rank_gap_study import STEP, TEN, placement_for
from kyu_selfplay_openings import SCOPES
import step_tune_study as study
from step_tune_study import choices as d


def fixture():
    deck = []
    for stage, count in d.PAIRS.items():
        for i in range(count):
            cohort = SCOPES[i % 2] if stage == "confirm" else SCOPES[0]
            deck.append({"opening": len(deck) + 1, "stage": stage, "cohort": cohort,
                         "actions": list(range(8)), "d4_sha256": d.digest([stage, i])})
    return {"recipes": d.recipes(d.read(d.ROOT / d.DEFAULT["path"], d.DEFAULT["sha256"])),
            "openings": deck, "opening_audit": {}}


def ladder(arm):
    return {r: arm if r in d.EDGES else d.BASE for r in d.RANKS}


def equal(slots):
    return [{"id": s["id"], "outcome": "W" if s["stronger_color"] == "B" else "L",
             "reason": "fixture", "verified": True} for s in slots]


class StepSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = fixture()
        cls.screen = d.stage_slots(cls.design, "screen")
        cls.first = d.select(cls.design, (cls.screen, equal(cls.screen)))
        cls.refine = d.stage_slots(cls.design, "refine", cls.first["ladder"])

    def test_play_defaults_and_local_grid(self):
        self.assertEqual(placement_for(STEP), TEN)
        for r, rules in self.design["recipes"].items():
            self.assertEqual(len(rules), 12 if r in ("6k", "4k") else 1)
            for rule in rules.values():
                self.assertEqual(sum(dict(rule).values()), 1000)
        for rank, five, eight in (("6k", 313, 117), ("4k", 220, 350)):
            rules = [dict(v) for v in self.design["recipes"][rank].values()]
            self.assertEqual([(c["raw"], c["direct5"], c["direct8"]) for c in rules],
                             [(s, five - cut, eight) for s in (50, 60, 70) for cut in (0, 20, 40, 60)])

    def test_balanced_pairs_fresh_repeats_and_fixed_opponents(self):
        used = set()
        confirm = d.stage_slots(self.design, "confirm", ladder("step1"))
        for slots, stage, size in zip((self.screen, self.refine, confirm), d.PAIRS, (3456, 2592, 11520), strict=True):
            self.assertEqual(len({s["id"] for s in slots}), size)
            self.assertEqual(set((s["panel"], s["edge"]) for s in slots), set(d.MATCHUPS))
            counts = Counter((s["edge"], s["method"], s["opening"], s["stronger_color"]) for s in slots)
            self.assertEqual(set(counts.values()), {4 if stage == "confirm" else 1})
            seeds = {v for s in slots for v in s["seeds"].values()}
            self.assertTrue(used.isdisjoint(seeds))
            used.update(seeds)
            for s in slots:
                for color, r in s["ranks"].items():
                    if r not in d.EDGES:
                        self.assertEqual(s["recipes"][color], self.design["recipes"][r][d.BASE])
        self.assertEqual(len(used), 13824)
        self.assertEqual(Counter(s["cohort"] for s in confirm), dict.fromkeys(SCOPES, 5760))
        other = d.stage_slots(self.design, "confirm", ladder("step11"))
        self.assertEqual(study.assignment_digest(confirm), study.assignment_digest(other))
        self.assertNotEqual(confirm, other)

    def test_bands_before_balance_then_smallest_edit_and_arm_order(self):
        cells = [dict(c) for c in self.first["cells"]]
        for c in cells:
            c["fitted_score_bp"] = 5000 if c["panel"] == "sl" else 6200
            if c["edge"] == "6k" and c["strong_arm"] == "step4":
                c["counts"] = dict(c["counts"], U=1)
                c["fitted_score_bp"] = 4070
            if c["edge"] == "6k-5k" and c["weak_arm"] == "step1":
                c["fitted_score_bp"] -= 10
        order = d.rank_options(cells, "6k")
        self.assertEqual([c["arm"] for c in order[:3]], [d.BASE, "step8", "step5"])
        self.assertEqual(order[-1]["outside_bp"], 34)
        self.assertEqual([c["arm"] for c in d.rank_options(cells, "4k")[:4]],
                         [d.BASE, "step4", "step1", "step8"])

    def test_two_full_decisions_and_no_other_changes(self):
        self.assertEqual(self.first["ladder"], dict.fromkeys(d.EDGES, ["step4", "step1"]))
        chosen = d.select(self.design, (self.screen, equal(self.screen)), shortlist=self.first["ladder"],
                          refine=(self.refine, equal(self.refine)))
        self.assertEqual(chosen["ladder"], ladder("step4"))
        self.assertEqual({c["counts"]["N"] for c in chosen["pooled_cells"]}, {192})
        self.assertEqual(len(chosen["pooled_cells"]), 18)

    def test_missing_attempt_ineligible_control_and_bad_ladder(self):
        rows = equal(self.screen)
        rows[0].update(reason="not_started", outcome="U", verified=False)
        with self.assertRaises(ValueError):
            d.select(self.design, (self.screen, rows))
        for row, s in zip(rows, self.screen):
            row["reason"] = "fixture"
            if s["edge"] == "4k" and s["strong_arm"] == d.BASE:
                row.update(outcome="U", verified=False)
        self.assertIsNone(d.select(self.design, (self.screen, rows))["ladder"])
        with self.assertRaises(ValueError):
            d.stage_slots(self.design, "confirm", {**ladder("step1"), "5k": "step1"})
        with self.assertRaises(ValueError):
            d.stage_slots(self.design, "refine", dict.fromkeys(d.EDGES, ["step1", "step1"]))
