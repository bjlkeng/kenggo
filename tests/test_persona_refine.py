"""Behavior checks for the follow-up strength experiment."""

from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools import persona_refit as fit
from tools import persona_refine as study
from tools import persona_refine_report as report
from tools import persona_recover as recover
from tools import persona_matches as game


def cohort():
    def player(k):
        sample = dict(low=.65, high=.65, n=96, counts={"W": 62}, faults=0)
        anchors = {a: dict(standard=sample, screen=dict(sample, n=40), locked=sample) for a in game.ANCHORS}
        return dict(panels=anchors, standard=game.BASE[k], locked=game.BASE[k])
    return {k: player(k) for k in game.BASE}, ["11kA", "3kD"]


class Refine(unittest.TestCase):
    def test_interrupted_attempt_cannot_be_scored_or_replayed_as_new(self):
        slots = list(game.pair("v2check", "11k", "A", "human", 34, game.BASE))
        r = recover.restart
        with tempfile.TemporaryDirectory() as path, patch.object(recover, "OLD", Path(path)), \
                patch.object(r, "ORIGINAL", Path(path)), patch.object(r, "START", 1):
            folder = Path(path) / "games" / slots[0]["id"]
            folder.mkdir(parents=True)
            (folder / "moves.jsonl").write_text('["B",20]\n')
            attempt = dict(id=slots[0]["id"], slot=slots[0], slot_sha256=r.json_hash(slots[0]),
                           freeze_sha256=r.FREEZE, invocation_id="first")
            study.save_json(folder / "attempt.json", attempt)
            row = recover.unconfirmed(slots[0], "first")
            self.assertEqual((row["outcome"], row["verified"], row["plies"]), ("U", False, 1))
            with self.assertRaises(ValueError):
                recover.unconfirmed(slots[0], "another")
            with self.assertRaisesRegex(ValueError, "restart boundary"):
                r.check_attempts([slots[0], slots[0]])
            (folder.parent / slots[1]["id"]).mkdir()
            with self.assertRaisesRegex(ValueError, "restart boundary"):
                r.check_attempts(slots)

    def test_control_uses_only_first_pairs_and_reuses_an_unchanged_setting(self):
        people, keys = cohort()
        settings = {k: {"proposed": people[k]["locked"]} for k in keys}
        settings["11kA"]["proposed"] = study.recipe("11kA", 0, 300)
        choice = dict(stage="check", pairs=150, controls=50, options=settings)
        with patch.object(study, "prior", return_value=(people, keys)):
            slots = study.schedule(choice)
        rows = {}
        for s in reversed(slots):
            early = int(s["pair"].split("-")[-1]) < 50
            balanced = early and s["variant"] == "proposed"
            result = "L" if balanced and s["stronger_color"] == "B" else "W"
            rows[s["id"]] = dict(verified=True, outcome=result)
        comp, details = report.matched(people, choice, slots, rows)
        self.assertEqual(comp["all"]["gain"], .25)
        self.assertEqual(comp["all"]["after"], 0.)
        self.assertGreater(comp["all"]["interval"][1], comp["all"]["interval"][0])
        self.assertEqual(details["11kA"]["new"]["human"]["n"], 100)
        self.assertEqual(details["3kD"]["old"], details["3kD"]["new"])
        self.assertEqual(details["3kD"]["error"]["interval"], [0., 0.])
        rows[slots[1]["id"]].update(verified=False, outcome="U")
        _, details = report.matched(people, choice, slots, rows)
        self.assertTrue(any(cell["faults"] for row in details.values() for rule in ["old", "new"]
                            for cell in row[rule].values()))

    def test_lineup_reports_last_result_even_if_worse(self):
        miss = dict(low=.40, high=.601, interval=[.36, .75], faults=0, counts={}, n=600)
        ok = dict(miss, high=.5)
        players = {"11kA": {"card": {"name": "Anya", "trial": [100, 900, 0, 0]}, "attempts": {
            "prior": report.attempt([100, 900, 0, 0], {"human": ok, "original": miss}),
            "check": report.attempt([110, 890, 0, 0], {"human": ok, "original": ok}),
            "repair1": report.attempt([150, 850, 0, 0], {"human": miss, "original": ok})}}}
        verdict = report.lineup(players)
        self.assertEqual(verdict["precise"], 0)
        self.assertEqual(verdict["misses"], ["11kA"])
        card = players["11kA"]["card"]
        self.assertEqual(card["matched"], [150, 850, 0, 0])
        self.assertEqual(card["trial"], [100, 900, 0, 0])
        self.assertFalse(card["check"]["inside"])
        self.assertEqual([s["high"] for s in card["scores"]], [60.1, 50.0])

    def test_fit_centers_each_player_and_respects_response_bounds(self):
        def series(start):
            return [(study.recipe("8kA", search, raw),
                     dict(n=100, counts={}, low=start + y, high=start + y))
                    for search, raw, y in [(100, 0, .1), (300, 0, .3), (300, 200, .2)]]

        _, matrix, _ = fit.centered(series(.2))
        np.testing.assert_allclose(matrix, fit.centered(series(.5))[1], atol=1e-12)
        np.testing.assert_allclose(fit.slopes(matrix, [1., .5], 1), [1., .5])
        scores = np.diag([1., 1., 1.])
        scores[:2, 2] = [-10, 20]
        np.testing.assert_allclose(fit.slopes(scores, [1., .5], 1), [0., 2.])

    def test_minimize_worse_reference_and_limit_retries(self):
        old = study.recipe("9kG", 100, 50)
        near = study.recipe("9kG", 150, 50)
        models = {ref: dict(search=1., sample=0., intercept=b, unresolved=0.)
                  for ref, b in zip(game.ANCHORS, (.30, .40))}
        series = [(old, {}), (near, {})]
        self.assertEqual(fit.select("9kG", series, models, [old], False), near)
        retry = fit.select("9kG", series, models, [old, near], True)
        self.assertGreaterEqual(sum(abs(a - b) for a, b in zip(near, retry)), 40)
        self.assertEqual(fit.pair_count("check", 34, 360000, 4.5), 150)
        self.assertEqual(fit.pair_count("repair1", 1, 360000, 4.5), 300)
        self.assertEqual(fit.pair_count("repair2", 1, 360000, 4.5), 500)
        with self.assertRaises(TimeoutError):
            fit.pair_count("repair1", 5, 20000, 6.5)

    def test_strict_range_includes_every_undecided_game(self):
        cell = dict(low=.4, high=.6, n=100, counts={"U": 20}, faults=5)
        self.assertTrue(study.passed(cell))
        for change in (dict(high=.601), dict(low=.399), dict(faults=6)):
            self.assertFalse(study.passed(dict(cell, **change)))

    def test_rate_dimensions_and_duplicate_history(self):
        people, _ = cohort()
        for k, recipe in game.BASE.items():
            self.assertEqual(study.recipe(k, *study.coordinates(recipe)), recipe)
        for total, raw in ((0, -1), (1001, 0), (840, 170)):
            with self.assertRaises(ValueError):
                study.recipe("11kA", total, raw)
        person = people["11kA"]
        self.assertEqual(len(list(study.history(person, "human"))), 2)
        person["locked"] = study.recipe("11kA", 0, 160)
        self.assertEqual(len(list(study.history(person, "human"))), 3)

    def test_common_streams_and_distinct_stages(self):
        players, keys = cohort()
        with patch.object(study, "prior", return_value=(players, keys)):
            scan = study.scan()
            slots = study.schedule(scan)
            self.assertEqual(len(slots), 2 * 2 * 3 * 48)
            self.assertEqual(len({g["id"] for g in slots}), len(slots))
            proposed = {k: {"proposed": scan["options"][k]["lower"]} for k in keys}
            proposed["3kD"]["proposed"] = players["3kD"]["locked"]
            choice = dict(stage="check", pairs=150, controls=50, options=proposed)
            check = study.schedule(choice)
            self.assertEqual(len(check), 2 * 2 * 300 + 2 * 100)
            with self.assertRaises(ValueError):
                study.schedule(dict(choice, pairs=149))
            with self.assertRaises(ValueError):
                study.schedule(dict(choice, options={"11kA": proposed["11kA"]}))
        seen = set()
        for series in (slots, check):
            inverse = {}
            for slot in series:
                who, rival, color, _ = next(game.sides(slot, "W"))
                enemy = "B" if color == "W" else "W"
                self.assertEqual(slot["recipes"][enemy], game.recipe(who[:-1], rival, game.BASE))
                for side in "BW":
                    tag = slot["pair"], slot["players"][side]
                    seed = slot["seeds"][side]
                    if tag in inverse:
                        self.assertEqual(seed, inverse[tag])
                    else:
                        self.assertNotIn(seed, seen)
                        seen.add(seed)
                        inverse[tag] = seed
            rows = {s["id"]: dict(verified=True, outcome="W") for s in series}
            stats = study.by_match(series, rows)
            for v in stats.values():
                self.assertEqual(v["counts"], Counter(W=v["n"]))
                self.assertEqual(v["low"], 1)
            rows[series[0]["id"]]["verified"] = False
            with self.assertRaises(ValueError):
                study.by_match(series, rows)
            with self.assertRaises(ValueError):
                study.by_match(series[1:], rows)
