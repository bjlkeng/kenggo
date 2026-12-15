from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fine_search_design as d
import fine_search_study as study
from kenggo.rank_gap_study import FINE, LIGHT, ORIGINAL, SIX, placement_for, study_for
from kyu_joint_schedule import CONFIG, digest, recipe
from kyu_selfplay_openings import SCOPES
import kyu_joint_evidence
import run_scratch_light as runner


def fixture():
    config = d.read(CONFIG)
    prior = {"recipes": {r: {d.BASE: recipe("direct_light", r, config, {})} for r in d.RANKS}}
    deck = []
    for stage, count in d.PAIRS.items():
        for i in range(count):
            deck.append({"opening": len(deck) + 1, "stage": stage, "cohort": SCOPES[i % 2],
                         "actions": list(range(8)), "d4_sha256": digest([stage, i])})
    return {"recipes": d.recipes(prior), "openings": deck}


def results(slots):
    return [{"id": s["id"], "outcome": "W" if s["stronger_color"] == "B" else "L",
             "reason": "fixture", "verified": True} for s in slots]


class FineDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = fixture()
        cls.screen = d.stage_slots(cls.design, "screen")
        cls.proposal = dict.fromkeys(d.RANKS, "step2")

    def test_shift_preserves_other_move_probabilities(self):
        for r, menu in self.design["recipes"].items():
            before = dict(menu[d.BASE])
            for a, rule in menu.items():
                after = dict(rule)
                self.assertEqual(after.get("raw"), before.get("raw"))
                self.assertEqual(sum(after.values()), 1000)
                self.assertEqual(before["greedy"] - after["greedy"], d.change(r, a))
        self.assertEqual([dict(rule).get("direct5", 0) for rule in self.design["recipes"]["12k"].values()],
                         [0, 20, 50, 100, 150, 200])
        self.assertEqual(dict(self.design["recipes"]["1k"]["step2"])["direct8"], 800)
        self.assertEqual(dict(self.design["recipes"]["9k"]["step2"])["direct5"], 88)

    def test_balanced_grid_and_independent_stages(self):
        used = set()
        for stage, count in d.PAIRS.items():
            slots = d.stage_slots(self.design, stage, None if stage == "screen" else self.proposal)
            self.assertEqual(len(slots), d.COUNTS[stage])
            self.assertEqual({s["stage"] for s in slots}, {stage})
            counts = Counter((s["method"], s["edge"], s["stronger_color"], s["cohort"]) for s in slots)
            self.assertEqual(set(counts.values()), {count // 2})
            seeds = {seed for s in slots for seed in s["seeds"].values()}
            self.assertEqual(len(seeds), 4 * count * len(d.CELLS))
            self.assertTrue(seeds.isdisjoint(used))
            used.update(seeds)
            if stage != "screen":
                alternate = d.stage_slots(self.design, stage, dict.fromkeys(d.RANKS, "step1"))
                self.assertEqual(study.assignment_digest(slots), study.assignment_digest(alternate))
                self.assertNotEqual(digest(slots), digest(alternate))

    def test_strength_response_centers_per_matchup_and_preserves_unresolved_width(self):
        def cell(edge, arm, win, u=0):
            return {"panel": "sl", "edge": edge, "strong_arm": arm, "weak_arm": None,
                    "eligible": True, "counts": {"W": win, "D": 0, "U": u, "N": 100}, "target": .5}
        cells = [cell("12k", d.BASE, 40), cell("12k", "step3", 60),
                 cell("11k", d.BASE, 30), cell("11k", "step2", 20), cell("1k", d.BASE, 45, 10)]
        d.fit(cells)
        # Centering gives 30 + 5 for the cross-products and 15,000 + 2,500 plus the 10,000 penalty.
        self.assertAlmostEqual(cells[0]["slope_per_100_searches"], 3500 / 27500)
        self.assertAlmostEqual(cells[0]["fitted_score"], (.40 + .50 - 50 * 35 / 27500) / 2)
        self.assertEqual(cells[-1]["fitted_loss"], .05)
        cells[1]["counts"]["W"] = 10
        d.fit(cells)
        self.assertEqual(cells[0]["slope_per_100_searches"], 0)

    def test_rejects_missing_reordered_and_cross_stage_data(self):
        rows = results(self.screen)
        for bad in (rows[:-1], rows[::-1], [{**rows[0], "reason": "not_started"}, *rows[1:]]):
            with self.assertRaises(ValueError):
                d.select(self.design, (self.screen, bad))
        with self.assertRaises(ValueError):
            d.select(self.design, (self.screen, rows), shortlist=self.proposal, refine=(self.screen, rows))
        with self.assertRaises(ValueError):
            d.stage_slots(self.design, "refine", dict.fromkeys(d.RANKS, d.BASE))

    def test_two_decisions_precede_confirmation_and_replay(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "schedules").mkdir()
            (root / "matches/blocks").mkdir(parents=True)
            pin = "f" * 64
            prior = study.schedule_record("screen", self.screen, "deck")
            study.create(root / "schedules/screen.json", prior)
            frozen = {"design_sha256": "deck", "assignment_sha256": {
                stage: study.assignment_digest(d.stage_slots(self.design, stage, self.proposal))
                for stage in ("refine", "confirm")}}
            stages = {}

            def run(stage, slots):
                if stage in study.LOCKS:
                    self.assertTrue((root / study.LOCKS[stage]).exists())
                stages[stage] = (slots, results(slots))
                return stages[stage][1]

            reason = study.play_stages(root, pin, frozen, self.design, self.screen, run, lambda *a, **kw: None)
            self.assertEqual(reason, "schedule_finished")
            self.assertEqual(list(stages), list(d.PAIRS))
            self.assertEqual(set(d.read(root / "selection.json")["ladder"].values()), {d.BASE})
            decision = d.read(root / "selection.json")
            self.assertEqual({c["counts"]["N"] for c in decision["pooled_cells"]}, {96})
            self.assertEqual(set(decision["rows_sha256"]), {"screen", "refine"})

            def replay(run, stage, slots, *args):
                self.assertEqual(slots, stages[stage][0])
                return {"rows": stages[stage][1], "blocks_complete": (len(slots) + 91) // 92, "attempted": len(slots)}

            with (patch.object(study, "load_inputs", return_value=(frozen, self.design, self.screen)),
                  patch.object(study, "original_service", return_value={"stop_reason": reason}),
                  patch.object(study, "reconstruct", side_effect=replay)):
                self.assertEqual(study.verify(root, pin)[2], decision)
                (root / "selection.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "decision"):
                    study.verify(root, pin)

    def test_no_ladder_from_failed_quality_gate(self):
        rows = results(self.screen)
        for s, row in zip(self.screen, rows, strict=True):
            if s["edge"] == "12k":
                row.update(verified=False, outcome="U")
        self.assertIsNone(d.select(self.design, (self.screen, rows))["ladder"])


class PlacementTests(unittest.TestCase):
    def test_new_run_is_isolated_from_the_original(self):
        self.assertIs(study_for(Path(FINE.name)), FINE)
        self.assertIs(runner.protocol(Path(FINE.name)), study)
        self.assertNotEqual(FINE.unit("matches"), LIGHT.unit("matches"))
        self.assertIs(placement_for(Path(LIGHT.name)), ORIGINAL)
        self.assertIs(placement_for(Path(FINE.name)), SIX)
        self.assertEqual(SIX.cpus, tuple(range(6)))
        self.assertTrue(SIX.matches({"CPUAffinity": "0-5", "CPUQuotaPerSecUSec": "6s"}))
        self.assertFalse(SIX.matches({"CPUAffinity": "0-5", "CPUQuotaPerSecUSec": "4s"}))

    def test_signature_gate_checks_each_of_six_workers(self):
        slots = [{"id": str(i), "receipt_sha256": "pin"} for i in range(10)]
        batch = {"worker_affinities": [list(SIX.cpus)] * 6, "rows": slots, "batch_histogram": {"1": 10}}
        with patch.object(kyu_joint_evidence, "ACTIVE", SIX):
            self.assertEqual(len(kyu_joint_evidence.signatures(batch, slots)), 10)
            batch["worker_affinities"][-1] = list(ORIGINAL.cpus)
            with self.assertRaisesRegex(ValueError, "affinity"):
                kyu_joint_evidence.signatures(batch, slots)
