import math
from dataclasses import replace
import unittest
from unittest.mock import Mock

from kenggo.adjudication import adjudicate
from kenggo.go import Game, Outcome
from kenggo.rl_returns import Segment, batch_targets, log_margin
from go_fixtures import dense, two_passes


def exchange(color="B"):
    game = Game.new(candidate_color=color)
    for action in (0, 60, 1, 61):
        game = game.play(game.position.to_play, action)
    return game


def scored(color="B", halfpoints=-21):
    game = two_passes(exchange(color))
    winner = "W" if halfpoints > 0 else "B"
    outcome = Outcome("empirical_score", "fixture", winner, halfpoints, "fixture only")
    return replace(game, status="resolved", outcome=outcome)


class RewardTests(unittest.TestCase):
    def test_log_scale_is_symmetric_and_keeps_large_margins_distinct(self):
        self.assertEqual(log_margin(0), 0)
        self.assertEqual(log_margin(100), 1)
        self.assertGreater(log_margin(250), 1)
        self.assertAlmostEqual(log_margin(10), 0.3608488067)
        self.assertAlmostEqual(log_margin(90), 0.9671267134)
        self.assertLess(log_margin(100) - log_margin(90), log_margin(20) - log_margin(10))
        for points in (.5, 10.5, 100.5, 250.5):
            self.assertEqual(log_margin(-points), -log_margin(points))

    def test_learner_sign_and_halfpoints_when_either_player_finishes(self):
        for color in ("B", "W"):
            for halfpoints in (-401, -1, 1, 401):
                with self.subTest(color=color, halfpoints=halfpoints):
                    game = scored(color, halfpoints)
                    expected = halfpoints / 2 if color == "W" else -halfpoints / 2
                    segment = Segment(game, (.25,))
                    binary, = batch_targets([segment], reward="win_loss")
                    margin, = batch_targets([segment], reward="log_margin")
                    self.assertEqual(binary.value_targets, (math.copysign(1, expected),))
                    self.assertAlmostEqual(margin.value_targets[0], log_margin(expected))
                    self.assertEqual(game.boundary(color).reward, binary.value_targets[0])

    def test_certified_score_includes_komi_once(self):
        game, _ = adjudicate(two_passes(Game.from_fixture(dense(), captured_white=6, candidate_color="B")))
        self.assertEqual(game.outcome.kind, "score")
        result, = batch_targets([Segment(game, (0.,))], reward="log_margin")
        self.assertAlmostEqual(result.value_targets[0], log_margin(-.5))

    def test_resignation_supplies_no_margin(self):
        game = exchange().resign("B")
        segment = Segment(game, (0.,))
        result, = batch_targets([segment], reward="win_loss")
        self.assertEqual(result.value_targets, (-1.,))
        with self.assertRaises(ValueError):
            batch_targets([segment], reward="log_margin")


class AdvantageTests(unittest.TestCase):
    def test_terminal_gae_from_fixed_learner_view(self):
        segment = Segment(scored(), (.2, -.3, .4))
        value_at = Mock(side_effect=AssertionError("Terminal state has no continuation"))
        result, = batch_targets([segment], reward="win_loss", gae_lambda=.5, value_at=value_at)
        for actual, expected in zip(result.advantages, (0., 1., .6), strict=True):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(result.value_targets, (.2, .7, 1.), strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_complete_game_targets_use_only_the_outcome_at_lambda_one(self):
        result, = batch_targets([Segment(scored("W"), (.5, -.1, .2))],
                                reward="log_margin", gae_lambda=1)
        for target in result.value_targets:
            self.assertAlmostEqual(target, log_margin(-10.5))

    def test_zero_lambda_uses_only_one_step_and_one_ignores_critic_error(self):
        segment = Segment(scored(), (.25, .75, -.5))
        one_step, = batch_targets([segment], reward="win_loss", gae_lambda=0)
        self.assertEqual(one_step.value_targets, (.75, -.5, 1.))
        unstable = Segment(scored(), (1.e18, -1.e18, 1.e18))
        full, = batch_targets([unstable], reward="win_loss", gae_lambda=1)
        self.assertEqual(full.value_targets, (1., 1., 1.))

    def test_chunk_and_cap_bootstrap_separately_without_leaking_a_reset(self):
        cut = exchange()
        capped = exchange("W").play("B", 2).truncate("game_wall_limit", candidate_color="W")
        observations = []

        def value_at(game):
            observations.append(game)
            return -.25 if game is cut else .75

        segments = [Segment(cut, (.25, -.5)), Segment(capped, (0.,)), Segment(scored(), (0.,))]
        first, second, last = batch_targets(segments, reward="win_loss", gae_lambda=1, value_at=value_at)
        self.assertEqual(observations, [cut, capped])
        self.assertEqual(first.value_targets, (-.25, -.25))
        self.assertEqual(second.value_targets, (.75,))
        self.assertEqual(last.value_targets, (1.,))

    def test_reject_bad_batch_before_bootstrapping(self):
        valid = Segment(exchange(), (.25,))
        pending = two_passes(exchange())
        unresolved, _ = adjudicate(two_passes(Game.new(candidate_color="B")))
        for invalid in (pending, unresolved, exchange().fail("scheduler"),
                        exchange().fail("bad_move", responsible="W"), exchange("W")):
            value_at = Mock(return_value=.2)
            with self.subTest(status=invalid.status), self.assertRaises(ValueError):
                batch_targets([valid, Segment(invalid, (.1,))], reward="win_loss", value_at=value_at)
            value_at.assert_not_called()

    def test_reject_missing_or_corrupt_inputs(self):
        end = scored()
        for batch in ([], [Segment(end, ())], [Segment(end, (0.,) * 4)],
                      [Segment(end, (float("nan"),))], [Segment(exchange(), (0.,))]):
            with self.assertRaises(ValueError):
                batch_targets(batch, reward="win_loss")
        with self.assertRaises(ValueError):
            batch_targets([Segment(exchange(), (0.,))], reward="win_loss", value_at=lambda game: math.inf)
        for lam in (-.01, 1.1, math.nan, True):
            with self.assertRaises(ValueError):
                batch_targets([Segment(end, (.1,))], reward="win_loss", gae_lambda=lam)
        with self.assertRaises(ValueError):
            batch_targets([Segment(end, (0.,))], reward="typo")
