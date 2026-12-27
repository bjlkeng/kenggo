"""Offline checks for the private player report. No networks or source games."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools import persona_calibration as study
from tools import persona_matches as design
from tools.persona_cards import opening
from tools.persona_match_report import verdict


def fixture():
    changed = dict(design.BASE, **{"6kH": [50, 450, 383, 117]})
    slots = design.schedule("screen", 1, 1, design.BASE) + design.holdout(changed, 2, 2)
    rows = {}
    for s in slots:
        stats = {"counts": [[1, 10]] * 10}
        status = "D" if s["stage"] != "control" else "L"
        if all(code not in design.ANCHORS for code in s["players"].values()):
            status = "W"
        rows[s["id"]] = {"verified": True, "outcome": status, "stats": {"colors": {"B": stats, "W": stats}}}
    return slots, rows, changed


class Calibration(unittest.TestCase):
    def test_paired_constant_interval_and_unresolved_score(self):
        fixed = {i: {"B": "W", "W": "U"} for i in range(20)}
        result, samples, _ = study.score([fixed], np.random.default_rng(7))
        self.assertEqual(result["n"], 40)
        self.assertEqual([result["low"], result["high"]], [.5, 1])
        self.assertLess(result["interval"][0], .5)
        self.assertEqual(result["interval"][1], 1.)
        self.assertTrue((samples == [.5, 1]).all())
        self.assertEqual(result["colors"]["W"]["U"], 20)
        with self.assertRaises(ValueError):
            study.score([{0: {"B": "W"}}], np.random.default_rng(7))

    def test_peers_reverse_results_and_control_uses_identical_blocks(self):
        slots, rows, settings = fixture()
        with patch.object(study, "DRAWS", 40), patch.object(study, "cards", lambda data: data):
            players, comparison = study.player_scores(slots, rows, settings)
        self.assertEqual(players["1kA"]["panels"]["peers"]["locked"]["low"], 1)
        self.assertEqual(players["1kJ"]["panels"]["peers"]["locked"]["high"], 0)
        self.assertEqual(players["1kA"]["panels"]["peers"]["locked"]["n"], 36)
        self.assertEqual(players["6kH"]["card"]["trial"], settings["6kH"])
        self.assertEqual(players["6kH"]["card"]["games"], 22)
        self.assertIsNone(players["6kA"]["card"]["trial"])
        self.assertEqual(comparison["changed"], 1)
        self.assertEqual(comparison["gain"], .5)
        self.assertIsNone(comparison["interval"])
        decision = verdict(players, comparison)
        self.assertEqual((decision["standard"], decision["both"]), (119, 120))
        self.assertFalse(decision["passed"])

    def test_corner_labels_do_not_treat_all_openings_as_star_or_komoku(self):
        self.assertIn("4–4", opening(.99, .005)[0])
        self.assertIn("3–4", opening(.03, .92)[0])
        self.assertEqual(opening(.46, .48)[0], "Mixed opening")
        self.assertEqual(opening(.2, .15)[0], "Other openings")
