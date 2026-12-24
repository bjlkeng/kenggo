"""Private joint output profile boundaries and web packaging."""

import json
import unittest

import numpy as np

from tools.persona_joint_site import profiles
from web.bundle import page


class JointProfiles(unittest.TestCase):
    def test_export_only_sends_40_game_point_weights_and_a_zero_default(self):
        rows = np.arange(120*128, dtype=float).reshape(120, 128)
        rates = np.zeros((120, 10))
        rates[67, 1] = .9
        package = profiles(rows, rates)
        self.assertEqual(set(package), {"id", "anonymous", "joint", "ranks"})
        self.assertTrue(package["joint"] and package["anonymous"])
        self.assertEqual(len(package["ranks"]), 12)
        for n in range(12):
            players = package["ranks"][f"{12-n}k"]
            self.assertEqual(list(players), ["default", *"ABCDEFGHIJ"])
            self.assertEqual(players["default"]["weights"], [0.] * 128)
            for i, code in enumerate("ABCDEFGHIJ"):
                self.assertEqual(players[code]["weights"], rows[n*10+i].tolist())
        self.assertIn("H · More 4-4 openings", json.dumps(package, ensure_ascii=False))
        rows[0, 0] += 1
        self.assertNotEqual(package["id"], profiles(rows, rates)["id"])
        for invalid in (rows[:119], np.zeros((120, 144)), rows * float("nan")):
            with self.assertRaises(ValueError):
                profiles(invalid, rates)

    def test_wrong_policy_or_profile_set_fails_before_loading_web_assets(self):
        with self.assertRaisesRegex(ValueError, "Joint profiles"):
            page(profiles={"joint": True})
        with self.assertRaisesRegex(ValueError, "Joint profiles"):
            page(joint_policy={})
        with self.assertRaisesRegex(ValueError, "Unexpected joint"):
            page(profiles={"joint": True}, joint_policy={"sha256": "wrong"})
