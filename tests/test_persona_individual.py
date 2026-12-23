import json
import unittest

import numpy as np

from tools.persona_individual import weights
from tools.persona_individual_site import package
from tools.persona_policy import shifted


def fixture():
    players = {}
    for i in range(120):
        counts = (40,) if i % 10 < 5 else (5, 10, 20, 40)
        players[str(i)] = {str(n): [i, n] + [0] * 142 for n in counts}
    return dict(default=[0] * 144, population=[-1] * 144, players=players)


class IndividualHistories(unittest.TestCase):
    def test_controls_keep_rank_cohort_and_history_length(self):
        profiles = fixture()
        for index in range(120):
            arms = weights(profiles, index)
            self.assertEqual(arms["correct"][:2], [index, 40])
            self.assertEqual(arms["shuffled"][:2], [shifted(index), 40])
            self.assertEqual(index // 5, shifted(index) // 5)
            self.assertEqual(arms["default"], profiles["default"])
            self.assertEqual(arms["population"], profiles["population"])
            for n in (5, 10, 20):
                if index % 10 >= 5:
                    self.assertEqual(arms[f"correct{n}"][:2], [index, n])
                    self.assertEqual(arms[f"shuffled{n}"][:2], [shifted(index), n])
                else:
                    self.assertNotIn(f"correct{n}", arms)

    def test_package_exports_only_the_default_and_matching_40_game_profiles(self):
        profiles = fixture()
        profiles["source"] = "forbidden name"
        rates = np.random.default_rng(13).random((120, 10))
        pack = package(profiles, rates)
        self.assertTrue(pack["anonymous"])
        self.assertNotIn("forbidden name", json.dumps(pack))
        self.assertEqual(len(pack["ranks"]), 12)
        for rank in range(12, 0, -1):
            entries = pack["ranks"][f"{rank}k"]
            self.assertEqual(list(entries), ["default", *"ABCDEFGHIJ"])
            self.assertEqual(entries["default"]["weights"], profiles["default"])
            for j, code in enumerate("ABCDEFGHIJ"):
                self.assertEqual(entries[code]["weights"][:2], [10 * (12-rank) + j, 40])
                self.assertIn("Known" if j < 5 else "Newly adapted", entries[code]["detail"])
        profiles["players"]["59"]["40"][3] = .1
        self.assertNotEqual(package(profiles, rates)["id"], pack["id"])
        profiles["players"]["59"]["40"][3] = float("nan")
        with self.assertRaises(ValueError):
            package(profiles, rates)
