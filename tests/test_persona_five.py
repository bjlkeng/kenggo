"""Checks for the five-player field calibration."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools import persona_five as study


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.base = study.d.BASE
        self.probes = study.screen(self.base)

    def test_screen_preserves_both_seats_and_fresh_color_pairs(self):
        slots = study.schedule(self.probes, self.base)
        self.assertEqual(len(slots), 3024)
        matches = defaultdict(list)
        seeds = set()
        for slot in slots:
            v = slot["variant"]
            matches[slot["pair"]].append(slot)
            seeds.update(slot["seeds"].values())
            for color, code in slot["players"].items():
                key = slot["rank"] + code
                recipe = study.d.recipe(slot["rank"], code, {**self.base, **self.probes["options"][v]})
                self.assertEqual(slot["recipes"][color], recipe)
                if key in study.TARGETS:
                    self.assertEqual(self.probes["options"][v][key][0], self.base[key][0])
        self.assertEqual(len(matches), 504)
        self.assertEqual(len(seeds), 1008)
        for cells in matches.values():
            self.assertEqual(Counter((v["variant"], v["stronger_color"]) for v in cells),
                             {(label, c): 1 for label in self.probes["options"] for c in "BW"})
            self.assertEqual(len({x["id"] for x in cells}), 6)

    def test_shared_matchup_requires_both_settings_to_agree_for_reuse(self):
        old = self.probes["options"]["old"]
        change = self.probes["options"]["small"]
        slots = study.schedule(study.choice("check", change, self.base), self.base)
        self.assertEqual(len(slots), 7920)
        self.assertEqual(len(study.schedule(study.choice("check", old, self.base), self.base)), 5664)
        mixed = dict(old, **{"8kA": change["8kA"]})
        slots = study.schedule(study.choice("check", mixed, self.base), self.base)
        self.assertEqual(len(slots), 5664 + 456)
        joint = [s for s in slots if set(s["players"].values()) == {"A", "I"} and s["rank"] == "8k"]
        self.assertEqual(len(joint), 56 + 24)
        repair = study.schedule(study.choice("repair1", mixed, self.base, ["8kA"]), self.base)
        self.assertEqual(len(repair), 1104)
        self.assertFalse(any(s["variant"] == "old" for s in repair))


class AnalysisTests(unittest.TestCase):
    def test_references_have_the_same_field_weight_as_peers(self):
        from tools import persona_five_fit as fit

        def games(win, n):
            return {j: dict(B=(win, True), W=(win, True)) for j in range(n)}

        sample = {c: games("W", 2) for c in "ABCDEFGHI"}
        sample.update(original=games("L", 15), human=games("U", 15))
        row = fit.score(sample)
        self.assertEqual(row["n"], 96)
        self.assertAlmostEqual(row["low"], 9 / 11)
        self.assertAlmostEqual(row["high"], 10 / 11)
        self.assertFalse(fit.passes(row))
        self.assertTrue(fit.passes(dict(n=100, faults=5, low=.4, high=.6, counts={"U": 20})))
        with self.assertRaises(ValueError):
            fit.score({"A": {0: {"B": ("U", False)}}})

    def test_old_controls_are_reused_only_if_both_players_match(self):
        from tools import persona_five_fit as fit

        base = study.d.BASE
        old = study.screen(base)["options"]["old"]
        plan = study.choice("check", dict(old, **{"8kA": study.d.shift(old["8kA"], -20)}), base)
        slots = study.schedule(plan, base)
        rows = {s["id"]: dict(outcome="W" if s["variant"] == "selected" else "L", verified=True)
                for s in slots}
        data = fit.groups(slots, rows)
        earlier, current = fit.matched(data, "8kI")
        self.assertEqual(len(earlier["A"]), 12)
        self.assertEqual(len(earlier["human"]), 60)
        self.assertEqual(earlier["C"], current["C"])
        self.assertNotEqual(earlier["A"], current["A"])
        self.assertEqual(fit.score({"A": earlier["A"]})["low"], 1)
        self.assertEqual(fit.score({"A": current["A"]})["low"], 0)

    def test_responses_are_centered_per_opponent(self):
        from tools import persona_five_fit as fit

        def series(offset):
            return [(x, offset + 1.1*x, 0., 100) for x in (0., .1)]
        model = fit.estimate({"A": series(.25), "B": series(.7)})
        self.assertAlmostEqual(model["slope"], 1.1)
        self.assertAlmostEqual(model["intercept"]["B"], .7)
        self.assertAlmostEqual(model["intercept"]["A"], .25)
        self.assertEqual(fit.effect("8kA", "I", {"8kA": -50, "8kI": 40}), -.09)
        self.assertEqual(fit.effect("8kI", "A", {"8kA": -50, "8kI": 40}), .09)


class EvidenceTests(unittest.TestCase):
    def test_resampling_respects_reversed_shared_game_and_constant_color_pairs(self):
        import numpy as np
        from tools import persona_five_report as report

        a = {i: dict(B=(c, True), W=("W", True)) for i, c in enumerate("LWLLWLLWWL")}
        b = {i: dict(W=("W" if g["B"][0] == "L" else "L", True), B=("L", True)) for i, g in a.items()}
        first, x = report.measure("8kA", {"I": a}, "matched")
        other, y = report.measure("8kI", {"A": b}, "matched")
        np.testing.assert_allclose(x + y, 1)
        self.assertEqual(first["low"] + other["high"], 1)
        constant = {i: dict(B=("W", True), W=("L", True)) for i in range(100)}
        row, _ = report.measure("8kI", {"A": constant}, "matched")
        self.assertLess(row["interval"][0], .5)
        self.assertGreater(row["interval"][1], .5)

    def test_8k_pair_is_released_together_and_earlier_controls_are_preserved(self):
        from tools import persona_five_report as report

        scores = {k: dict(inside=k != "8kI") for k in study.TARGETS}
        self.assertEqual(report.accepted(scores), {"12kJ", "7kJ", "6kC"})
        before = dict(matched=[30, 746, 224, 0], trial=[70, 730, 200, 0], scores=[], check={"source": "Earlier"})
        result = dict(low=.45, high=.48, interval=[.38, .54], n=320)
        after = report.card(before, [30, 696, 274, 0], dict(field=result, original=result, human=result))
        self.assertEqual(before["matched"], after["previous"]["matched"])
        self.assertEqual(before["trial"], after["trial"])
        self.assertNotIn("previous", before)

    def test_frozen_rival_only_replaces_the_shared_match(self):
        from tools import persona_five_fit as fit

        base = study.d.BASE
        old = study.screen(base)["options"]["old"]
        updated = dict(old, **{"8kI": study.d.shift(old["8kI"], 40)})
        history = [None]
        for plan, outcome in ((study.choice("check", old, base), "W"),
                              (study.choice("repair1", updated, base, ["8kI"]), "L")):
            slots = study.schedule(plan, base)
            rows = {s["id"]: dict(outcome=outcome, verified=True) for s in slots}
            history.append(dict(plan=plan, data=fit.groups(slots, rows)))
        current, checked = fit.latest(history)
        self.assertEqual(checked["8kA"], [old["8kA"]])
        self.assertEqual(checked["8kI"], [old["8kI"], updated["8kI"]])
        self.assertEqual(fit.score(current["8kA"])["n"], 1144)
        self.assertEqual(fit.score(current["8kI"])["n"], 1104)
        self.assertEqual(fit.score(current["8kA"])["counts"], Counter(W=1088, L=56))
        self.assertEqual(fit.score({"A": current["8kI"]["A"]})["counts"], Counter(W=56))
