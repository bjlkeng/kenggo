import unittest

import numpy as np

from kenggo.go import Game, PASS
from go_fixtures import ko_patches, point
from tools.persona_data import Replay, signal
from tools.persona_groups import COUNTS, select
from tools.persona_policy import player_id, shifted
from tools.persona_score import summarize, weights


class HistoricalPilot(unittest.TestCase):
    def test_summary_tags_use_only_reference_and_requested_prefix(self):
        rates = np.random.default_rng(90).uniform(.1, .2, (12, 10, len(COUNTS), 5))
        rates[0, 5, 0, 3] = .99
        rates[0, 5, -1, 2] = .99
        original = select(rates)
        self.assertEqual(original["5"][5], 6)
        self.assertEqual(original["40"][5], 4)
        rates[:, 5:, 1:] = .9
        changed = select(rates)
        self.assertEqual(original["5"], changed["5"])
        for window in original:
            for player in range(120):
                if player % 10 < 5:
                    self.assertEqual(original[window][player], changed[window][player])

    def test_rotated_control_preserves_shared_style_ties(self):
        tags = {str(n): list(range(10)) * 12 for n in COUNTS}
        profiles = dict(styles=list("ABCDEFGHIJ"), population=None, default=None)
        tags["40"][6] = 5
        row = weights(profiles, tags, 5)
        self.assertEqual(row["correct"], row["shuffled"])
        self.assertEqual((row["correct5"], row["shuffled5"]), ("F", "G"))

    def test_control_profiles_are_disjoint_within_rank_and_cohort(self):
        players = [player_id(i, held) for i in range(60) for held in (False, True)]
        self.assertEqual(sorted(players), list(range(120)))
        self.assertEqual(set(map(shifted, players)), set(players))
        for i in players:
            self.assertNotEqual(i, shifted(i))
            self.assertEqual(i // 5, shifted(i) // 5)

    def test_replay_masks_include_captures_and_exclude_suicide_ko_and_terminal(self):
        g = Replay.new()
        for action in [1, 0, 19, 38, 57, 20, 39, 18, 37, 100, PASS, PASS]:
            self.assertEqual(g.legal_mask(), Game.legal_mask(g))
            g = g.play(g.position.to_play, action)
        self.assertEqual(g.legal_mask(), Game.legal_mask(g))
        for stones in [("B.B", "WBW", ".W."), ("B.B", "BBB", "...")]:
            board = [line.ljust(19, ".") for line in stones] + ["." * 19] * 16
            with self.subTest(stones=stones):
                g = Replay.from_fixture(board, to_play="W")
                self.assertEqual(g.legal_mask(), Game.legal_mask(g))
        g = Replay.from_fixture(ko_patches()).play("B", point(3, 4))
        self.assertFalse(g.legal_mask()[point(3, 3)])
        self.assertEqual(g.legal_mask(), Game.legal_mask(g))

    def test_retrieval_cannot_use_rank_as_an_identifier(self):
        profiles = np.random.default_rng(23).integers(1, 100, (120, 10))
        pairs = np.stack([profiles, profiles], axis=1)
        counts = np.stack([pairs, np.full_like(pairs, 100)], -1)
        self.assertEqual(signal(counts)["correct"], 120)
        shuffled = counts.reshape(12, 10, 2, 10, 2)
        shuffled[:, :, 1] = np.roll(shuffled[:, :, 1], 1, axis=1)
        self.assertEqual(signal(shuffled)["correct"], 0)

    def test_game_weighting_and_difference_direction(self):
        games = []
        for j in range(600):
            nll = 1 + j % 2
            metrics = {arm: [nll, .4] for arm in ("base", "population", "shuffled", "default")}
            metrics["correct"] = [nll - .25, .5]
            games.append(dict(metrics=metrics, moves=nll))
        summary = summarize(games)
        self.assertEqual(summary["metrics"]["base"]["nll"], 1.5)
        self.assertAlmostEqual(summary["metrics"]["base"]["pooled"], 5/3)
        self.assertEqual(summary["gains"]["shuffled"]["ci"], [.25, .25])
        with self.assertRaises(ValueError):
            summarize(games[:-1])
