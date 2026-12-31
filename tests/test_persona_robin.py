"""Small checks for the private tournament and style measurements."""

from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tools import persona_robin as study


class Tournament(unittest.TestCase):
    def test_round_is_complete_and_uses_the_selected_player_per_color(self):
        mixes = dict(study.design.BASE, **{"6kA": [200, 300, 200, 300]})
        seeds = {}
        for n in study.ROUNDS:
            games = study.schedule(n, mixes)
            self.assertEqual(len(games), 1584)
            counts = Counter()
            for s in games:
                self.assertEqual(s["opening_actions"], [])
                color = s["stronger_color"]
                x, y = s["players"][color], s["players"]["BW".replace(color, "")]
                counts[s["rank"], x, y, color] += 1
                for side, code in s["players"].items():
                    self.assertEqual(s["arms"][side], "human" if code == "human" else "mixture")
                    self.assertEqual(s["recipes"][side], study.design.recipe(s["rank"], code, mixes))
                    k = n, s["rank"], x, y, code
                    self.assertEqual(seeds.setdefault(k, s["seeds"][side]), s["seeds"][side])
            self.assertEqual(counts, {(r, a, b, c): 1 for r in study.design.RANKS
                                      for a, b in study.PAIRS for c in "BW"})
        self.assertEqual(len(set(seeds.values())), 12672)

    def test_references_face_each_other_as_both_colors(self):
        games = list(study.pair("4k", "original", "human", 3, {}))
        self.assertEqual({g["stronger_color"] for g in games}, set("BW"))
        for g in games:
            self.assertEqual(g["recipes"][g["stronger_color"]],
                             [["raw", 60], ["greedy", 410], ["direct5", 180], ["direct8", 350]])
        with self.assertRaises(ValueError):
            list(study.pair("6k", "A", "A", 1, {}))


class CommonBoards(unittest.TestCase):
    def test_same_choices_accumulate_and_the_two_controls_isolate_their_input(self):
        import numpy as np
        from tools import persona_robin_boards as boards

        policy = np.tile([.5, .3, .2], (10, 1))
        choices = np.tile([0, 1, 1], (10, 1))
        mixes = np.tile([200, 300, 400, 100], (10, 1))
        np.testing.assert_allclose(boards.distributions(policy, choices, mixes)[0], [.4, .56, .04])
        self.assertTrue(np.allclose(boards.compare(policy, choices, mixes, mixes[0]), 0))
        mixes[1] = [200, 800, 0, 0]
        np.testing.assert_allclose(boards.compare(policy, choices, mixes, mixes[0])[0], [0, 0, .5, 0, .5])
        mixes[1] = mixes[0]
        policy[1] = [.3, .5, .2]
        choices[1, 0] = 1
        np.testing.assert_allclose(boards.compare(policy, choices, mixes, mixes[0])[0], [.2, 1, .34, .34, 0])

    def test_direct_search_reuses_scores_and_obeys_mover_and_legality(self):
        from kenggo.go import Game
        from tools import persona_robin_boards as boards

        game = Game.new()
        policy = [1 / 8] * 8 + [0.] * 354
        leads = {}

        def choose(g):
            return boards.actions(g, policy, leads, lambda s: 7 - s.moves[-1].action)
        self.assertEqual(choose(game), [0, 4, 7])
        self.assertEqual(len(leads), 8)
        self.assertEqual(boards.actions(game, policy, leads), [0, 4, 7])
        self.assertEqual(choose(game.play("B", 31)), [0, 0, 0])
        with self.assertRaises(ValueError):
            choose(game.play("B", 0))


class Measurement(unittest.TestCase):
    def test_permutation_is_within_level_and_handles_ties(self):
        import numpy as np
        from tools import persona_robin_stats as stats

        players = np.arange(10)[None, :, None] + np.arange(12)[:, None, None]
        same = stats.repeatability(players, players + 1, draws=499)
        self.assertEqual(same["all"]["identified"], 120)
        self.assertEqual(same["all"]["p"], 1 / 500)
        self.assertEqual(same["all"]["product"], 8.25)
        flipped = stats.repeatability(players, -players, draws=499)
        self.assertLess(flipped["all"]["product"], 0)
        self.assertEqual(flipped["all"]["p"], 1)
        tied = stats.repeatability(players * 0, players * 0, draws=499)
        self.assertAlmostEqual(tied["all"]["identified"], 12)
        self.assertEqual(tied["all"]["p"], 1)

    def test_outcome_reversed_by_seat_and_undecided_kept(self):
        from tools import persona_robin_stats as stats

        ref = list(study.pair("6k", "original", "human", 2, {}))
        for s in ref:
            self.assertEqual(stats.results(s, "W"), {"original": "W", "human": "L"})
            self.assertEqual(stats.results(s, "D"), {"original": "D", "human": "D"})
            self.assertEqual(stats.results(s, "U"), {"original": "U", "human": "U"})
        row = stats.breakdown(Counter(W=13, L=1, D=1, U=1), 1)
        self.assertEqual(row["low"], 13.5 / 16)
        self.assertEqual(row["high"], 14.5 / 16)
        self.assertTrue(row["quality"])

    def test_excluded_fault_is_still_a_scored_start(self):
        from tools import persona_robin_stats as stats

        slots = study.schedule(1, study.design.BASE)
        games = {s["id"]: dict(verified=False, stats=None, outcome="U") for s in slots}
        table, counts, anchors = stats.collect([(1, {}, slots, games)])
        self.assertFalse(counts.any() or anchors.any())
        self.assertEqual(len(table["6k", "original", "human"]), 1)
        self.assertEqual(list(table["6k", "original", "human"].values()), [{"B": "U", "W": "U"}])


    def test_comparisons_count_each_start_once_and_keep_references_separate(self):
        from tools import persona_robin_stats as stats

        slots = study.schedule(1, study.design.BASE)
        games = {s["id"]: dict(verified=True, outcome="W") for s in slots}
        scores = stats.aggregate([(1, {}, slots, games)])
        self.assertEqual(scores["peers"]["n"], 1080)
        self.assertEqual(scores["black"]["n"], 1584)
        self.assertEqual(scores["black"]["low"], .5)
        for label, n in [("original", 240), ("human", 240), ("engines", 24)]:
            self.assertEqual(scores[label]["n"], n)
            self.assertEqual(scores[label]["low"], 1.)

    def test_behavior_pools_eligible_counts_before_centering(self):
        import numpy as np
        from tools import persona_robin_stats as stats

        rows = np.ones((8, 12, 12, 10, 2), dtype=int)
        rows[0, ..., :] = (0, 3)
        rows[1, ..., :] = (0, 9)
        a, b = stats.halves(rows)
        np.testing.assert_allclose(a, .5)
        np.testing.assert_allclose(b, .25)
        values = [np.full((45, 5), v) for v in (0, 1, 1, 1, 1, 1, 1, 1, 1)]
        summary = stats.board_summary(values, [1, 1, 2, 3, 4, 5, 6, 7, 8])
        np.testing.assert_allclose(summary["mean"], 8 / 9)
        self.assertEqual(summary["n"], 9)
        self.assertGreaterEqual(summary["interval"][0][0], .5)
        self.assertEqual(summary["interval"][1][0], 1)

    def test_pair_agreement_requires_fixed_mixes_and_a_positive_inner_product(self):
        import numpy as np
        from tools import persona_robin_stats as stats

        odd = np.zeros((12, 10, 10))
        odd[0, 0, 7] = .5
        settings = {key: [i, 1000 - i, 0, 0] for i, key in enumerate(study.design.BASE)}
        for code in "BC":
            settings["12k" + code] = settings["12kA"]
        summary = stats.same_mix(odd, odd, settings)
        self.assertEqual(summary, dict(pairs=3, aligned=2, later=2))
        self.assertEqual(stats.same_mix(odd, -odd, settings)["aligned"], 0)


class InterruptedRound(unittest.TestCase):
    def test_boundary_does_not_repeat_unfinished_starts(self):
        import tempfile
        from unittest.mock import patch
        from tools import persona_robin_recovery as recovery

        slots = study.schedule(6, study.design.BASE)
        self.assertEqual(sum(len(s[-1]) for s in recovery.SEGMENTS), 30)
        seen = []
        for _, lo, hi, *_ in (*recovery.SEGMENTS, *recovery.FINISH):
            seen.extend(slots[lo:hi])
            self.assertEqual(len(set(s["pair"] for s in slots[lo:hi])), (hi - lo) // 2)
        self.assertEqual(seen, slots)
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            with patch.object(recovery, "SEGMENTS", [(a,), (b,)]), patch.object(recovery, "FINISH", ()):
                with self.assertRaises(ValueError):
                    recovery.game_root(6, "game")
                (a / "games/game").mkdir(parents=True)
                self.assertEqual(recovery.game_root(6, "game"), a)
                (b / "games/game").mkdir(parents=True)
                with self.assertRaises(ValueError):
                    recovery.game_root(6, "game")
                self.assertEqual(recovery.game_root(7, "other").name, "round-7")
