"""Behavior checks for field calibration around 50%."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools import persona_eight as e


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.base = e.d.BASE
        self.probe = e.screen(self.base)["options"]["probe"]

    def test_probe_uses_identical_streams_and_only_changes_five_candidate_search(self):
        plan = e.screen(self.base)
        slots = e.schedule(plan, self.base)
        self.assertEqual(len(slots), 3552)
        series = defaultdict(list)
        for slot in slots:
            series[slot["pair"]].append(slot)
        self.assertEqual(len(series), 888)
        for games in series.values():
            self.assertEqual(len(games), 4)
            for a, b in zip(games[:2], games[2:]):
                self.assertEqual(a["players"], b["players"])
                self.assertEqual(a["seeds"], b["seeds"])
                self.assertNotEqual(a["variant"], b["variant"])
        self.assertEqual(len({v for s in slots for v in s["seeds"].values()}), 1776)
        for k, change in e.PROBES.items():
            self.assertEqual(self.probe[k][2] - self.base[k][2], change)
            self.assertEqual(self.probe[k][::3], self.base[k][::3])

    def test_first_check_shares_the_9k_series_and_both_sides_determine_reuse(self):
        plan = e.choice("check", self.probe, self.base, e.TARGETS)
        slots = e.schedule(plan, self.base)
        self.assertEqual(Counter(g["variant"] for g in slots), {"old": 1904, "selected": 7248})
        chosen = dict(plan["options"]["old"])
        chosen["9kE"] = self.probe["9kE"]
        mixed = e.schedule(e.choice("check", chosen, self.base, e.TARGETS), self.base)
        controls = [s for s in mixed if s["variant"] == "old"]
        self.assertEqual(len(controls), 240)
        self.assertEqual(sum(set(s["players"].values()) == {"E", "G"} for s in controls), 16)
        repair = e.schedule(e.choice("repair1", chosen, self.base, ["9kE"]), self.base)
        self.assertEqual(len(repair), 912)
        self.assertTrue(all(s["variant"] == "selected" for s in repair))

    def test_rejects_invalid_settings(self):
        bad = dict(self.probe, **{"6kF": [100, 400, 500, 0]})
        with self.assertRaises(ValueError):
            e.schedule(e.choice("check", bad, self.base, e.TARGETS), self.base)


class EstimationTests(unittest.TestCase):
    def test_weighted_interval_matches_enumeration_including_draws_and_faults(self):
        import itertools
        from tools import persona_eight_fit as calc

        def series(games):
            return {i: {"B": (a, a != "U"), "W": (b, b != "U")} for i, (a, b) in enumerate(games)}
        a, b = series(["WW", "LD", "UL"]), series(["WL", "UU", "DL", "WW"])
        row = calc.measure({"A": a, "human": b})
        self.assertEqual((row["n"], row["faults"]), (14, 3))
        self.assertAlmostEqual(row["low"], (2.5/6 + 3.5/8)/2)
        self.assertAlmostEqual(row["high"], (3.5/6 + 5.5/8)/2)
        for side, (p, q) in enumerate([([2, .5, 0], [1, 0, .5, 2]), ([2, .5, 1], [1, 2, .5, 2])]):
            dist = sorted((sum(i)/6 + sum(j)/8)/2 for i in itertools.product(p, repeat=3)
                          for j in itertools.product(q, repeat=4))
            index = int(.025 * len(dist))
            self.assertAlmostEqual(row["interval"][side], dist[index if not side else -1-index])
        with self.assertRaises(ValueError):
            calc.measure({"A": {0: {"B": ("W", True)}}})

    def test_field_must_cover_half_even_if_all_observed_endpoints_fit(self):
        from tools import persona_eight_fit as calc

        def games(n):
            return {i: {"B": ("W", True), "W": ("W" if i < n else "L", True)} for i in range(24)}
        rivals = [*"ABCDEFGHI", "human", "original"]
        balanced = calc.assess({r: games(0) for r in rivals})
        self.assertTrue(balanced["passed"])
        self.assertLess(balanced["panels"]["field"]["interval"][0], .5)
        self.assertGreater(balanced["panels"]["field"]["interval"][1], .5)
        high = calc.assess({r: games(4) for r in rivals})
        self.assertTrue(all(x["inside"] for x in high["panels"].values()))
        self.assertFalse(high["passed"])
        weak = {r: games(0) for r in rivals}
        weak["original"] = games(6)
        self.assertFalse(calc.assess(weak)["passed"])

    def test_one_changed_9k_player_updates_both_scores_and_paired_controls(self):
        from tools import persona_eight_fit as calc

        base = e.d.BASE
        chosen = e.screen(base)["options"]["old"]
        changed = dict(chosen, **{"9kE": e.d.shift(chosen["9kE"], -30)})
        history = [None]
        for plan, outcome in ((e.choice("check", changed, base, e.TARGETS), "W"),
                              (e.choice("repair1", chosen, base, ["9kE"]), "L")):
            slots = e.schedule(plan, base)
            rows = {s["id"]: dict(outcome=outcome if s["variant"] == "selected" else "L", verified=True)
                    for s in slots}
            history.append(dict(plan=plan, data=calc.groups(slots, rows)))
        old, new = calc.matched(history[1]["data"], "9kG")
        self.assertEqual(len(old["E"]), 8)
        self.assertEqual(len(new["original"]), 24)
        self.assertEqual(old["B"], new["B"])
        self.assertNotEqual(old["E"], new["E"])
        latest, checked = calc.fit.latest(history)
        self.assertEqual(len(checked["9kG"]), 1)
        self.assertEqual(calc.fit.score(latest["9kG"])["n"], 912)
        self.assertEqual(calc.fit.score({"G": latest["9kE"]["G"]})["counts"], Counter(L=48))
        self.assertEqual(calc.fit.score({"E": latest["9kG"]["E"]})["counts"], Counter(W=48))

    def test_fitted_options_freeze_a_passing_rival_and_avoid_previous_attempts(self):
        from tools import persona_eight_fit as calc

        base = e.d.BASE
        panel = dict(peers=dict(intercept={r: .5 for r in "ABCDEFGHI"}, slope=1.))
        models = {k: dict(panels=panel, adjustment=0.) for k in e.TARGETS}
        checked = {k: [base[k]] for k in e.TARGETS}
        checked["9kG"] = [e.d.shift(base["9kG"], -20)]
        moves = calc.select(models, base, ["9kE"], checked)
        self.assertEqual(moves["9kG"], -20)
        self.assertGreaterEqual(abs(moves["9kE"]), 15)
        self.assertEqual(moves["3kI"], 0)


class PublicationTests(unittest.TestCase):
    def test_two_earlier_mix_records_survive_and_9k_changes_are_joint(self):
        from tools import persona_eight_report as report

        base = dict(matched=[100,720,180,0], scores=[], trial=[100,900,0,0], check=dict(source="Last"),
                    previous=dict(matched=[100,800,100,0], check=dict(source="Old")))
        cell = dict(n=240, low=.49, high=.51, interval=[.42,.58])
        row = dict(mix=[100,755,145,0], panels=dict(field=cell, human=cell, original=cell), passed=True)
        revised = report.card(base, row)
        self.assertEqual(revised["priorMix"], {k: v for k, v in base.items() if k != "trial"})
        self.assertNotIn("previous", revised)
        self.assertEqual(revised["matched"], row["mix"])
        self.assertEqual(revised["trial"], base["trial"])
        self.assertEqual(revised["check"]["field"]["interval"], [42.,58.])
        failed = dict(row, passed=False)
        with self.assertRaises(ValueError):
            report.card(base, failed)
        current = {k: failed if k == "9kG" else row for k in e.TARGETS}
        self.assertEqual(report.accepted(current), set(e.TARGETS) - {"9kE", "9kG"})

    def test_other_players_only_get_the_reverse_side_of_accepted_games(self):
        from tools import persona_eight_report as report

        pair = {0: dict(B=("W", True), W=("U", False))}
        updated = {0: dict(B=("L", True), W=("W", True))}
        table = {"6kF": {"C": pair}, "6kC": {"F": report.inverse(pair), "A": pair}}
        sample = {"6kF": {"C": updated}}
        before = report.sensitivity(table, sample, set())
        self.assertEqual(before["6kC"]["refreshed"], 0)
        self.assertEqual(before["6kC"]["old"]["faults"], 2)
        field = report.sensitivity(table, sample, {"6kF"})
        self.assertEqual(field["6kC"]["refreshed"], 1)
        self.assertEqual(field["6kC"]["current"]["colors"]["W"], Counter(W=1, U=1))
        self.assertEqual(field["6kC"]["current"]["faults"], 1)
        self.assertEqual(field["6kF"]["current"]["n"], 2)
        self.assertEqual(table["6kC"]["F"], report.inverse(pair))
