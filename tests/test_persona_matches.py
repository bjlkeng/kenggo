from collections import Counter
import unittest

from tools import persona_matches as study


class Schedule(unittest.TestCase):
    def test_coverage_pairs_and_identity(self):
        slots = study.schedule("screen", 2, 1, study.BASE)
        self.assertEqual(len(slots), 2040)
        self.assertEqual(len({s["id"] for s in slots}), len(slots))
        counts = Counter()
        seeds = set()
        for a, b in zip(slots[::2], slots[1::2]):
            self.assertEqual(a["pair"], b["pair"])
            self.assertFalse(a["opening_actions"])
            for side, reverse in (("B", "W"), ("W", "B")):
                for k in ("players", "recipes", "seeds"):
                    self.assertEqual(a[k][side], b[k][reverse])
                self.assertNotIn(a["seeds"][side], seeds)
                seeds.add(a["seeds"][side])
            for s in (a, b):
                for who, rival, color, result in study.sides(s, "W"):
                    self.assertEqual(result, "W" if color == s["stronger_color"] else "L")
                    counts[who, rival, color] += 1
        for who in study.BASE:
            for color in "BW":
                for opponent in (*study.LETTERS, *study.ANCHORS):
                    expected = 2 if opponent in study.ANCHORS else int(who[-1] != opponent)
                    self.assertEqual(counts[who, opponent, color], expected)
        self.assertEqual(study.player_id("6k", "H"), 67)
        self.assertEqual(study.player_id("1k", "J"), 119)
        self.assertEqual(study.player_id("12k", "original"), -1)
        self.assertEqual(study.STANDARD["4k"], [60, 410, 180, 350])

    def test_anchors_drive_search_only_and_never_use_validation(self):
        slots = study.schedule("screen", 1, 1, study.BASE)
        for outcome, shift in [("U", 0), ("W", -100), ("L", 100), ("D", 0)]:
            result = study.calibrate(slots, {s["id"]: outcome for s in slots})
            for key, weights in result.items():
                self.assertEqual(sum(weights), 1000)
                self.assertGreaterEqual(min(weights), 0)
                self.assertEqual(weights[0], study.BASE[key][0])
                self.assertEqual(weights[1], min(1000 - weights[0], study.BASE[key][1] - shift))
        split = {s["id"]: "W" if "human" in s["players"].values() else "L" for s in slots}
        self.assertEqual(study.calibrate(slots, split), study.BASE)
        slots[0]["stage"] = "holdout"
        with self.assertRaises(ValueError):
            study.calibrate(slots, split)

    def test_standard_controls_share_only_the_matched_streams(self):
        settings = dict(study.BASE, **{"6kH": study.shift(study.BASE["6kH"], 80)})
        trial = study.holdout(settings, 2, 1)
        self.assertEqual(len(trial), 2048)
        self.assertEqual(len({s["id"] for s in trial}), 2048)
        control = {s["id"]: s for s in trial if s["stage"] == "control"}
        self.assertEqual(len(control), 8)
        for game in trial:
            if game["stage"] != "holdout":
                continue
            for side, code in game["players"].items():
                expected = study.recipe(game["rank"], code, settings)
                self.assertEqual(game["recipes"][side], expected)
            key = game["id"].replace("holdout-", "control-")
            if key in control:
                self.assertEqual(game["seeds"], control[key]["seeds"])
                self.assertEqual(game["players"], control[key]["players"])
                self.assertNotEqual(game["recipes"], control[key]["recipes"])
                for side, code in game["players"].items():
                    self.assertEqual(control[key]["recipes"][side], study.recipe(game["rank"], code, study.BASE))
        self.assertEqual(study.size_holdout(120, 53400, 150000), (23, 4))
        self.assertEqual(study.size_holdout(0, 53400, 190000), (48, 4))
        with self.assertRaises(TimeoutError):
            study.size_holdout(0, 53400, 20)

    def test_names_cover_the_saved_keys(self):
        from tools.persona_names import NAMES
        self.assertEqual(set(NAMES), set(study.BASE))
        self.assertEqual(len(set(NAMES.values())), 120)
        self.assertTrue(all(key[-1] == name[0] for key, name in NAMES.items()))
