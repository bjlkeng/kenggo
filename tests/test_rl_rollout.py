from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from kenggo.encoding import encode
from kenggo.go import Game, PASS
from kenggo.rl_ppo import prepare_batch
from kenggo.rl_returns import batch_targets, log_margin
from kenggo.rl_rollout import Episode, EpisodeError, value_inputs
from go_fixtures import CYCLE, cap_actions, dense, ko_patches


def prefix(game, actions):
    for action in actions:
        game = game.play(game.position.to_play, action)
    return game


def empirical_score(game):
    return SimpleNamespace(snapshot=game.snapshot, status="resolved", reason="fixture",
                           white_minus_black_halfpoints=3, evidence="fixture only")


class TurnTests(unittest.TestCase):
    def test_white_opening_capture_pass_and_saved_pre_move_history(self):
        opponent = Mock(side_effect=[1, 19, PASS])
        episode = Episode(Game.new(candidate_color="W"), opponent)
        first = episode.observe()
        self.assertEqual(first["history_actions"].tolist(), [-1] * 63 + [1])
        self.assertEqual(first["history_colors"].tolist(), [0] * 63 + [-1])
        self.assertFalse(first["rank_valid"].any())
        self.assertFalse(first["scalar_valid"][9:].any())
        self.assertEqual(first["scalars"][:2].tolist(), [0, 6.5])
        first["legal"][:] = False
        episode.step(0, log_prob=-2., value=.5)
        self.assertEqual(episode.game.position.captured_white, 1)
        self.assertEqual(episode.game.position.board[0], ".")
        episode.step(20, log_prob=-3., value=-.25)
        row = episode.cut()
        self.assertEqual([d.action for d in row.decisions], [0, 20])
        self.assertEqual(row.segment.values, (.5, -.25))
        self.assertTrue(row.decisions[0].inputs["legal"][0])
        self.assertEqual(row.decisions[1].inputs["history_actions"][-3:].tolist(), [1, 0, 19])
        self.assertEqual([c.args[0].position.to_play for c in opponent.call_args_list], ["B"] * 3)
        last = episode.observe()
        self.assertEqual(last["history_actions"][-5:].tolist(), [1, 0, 19, 20, PASS])
        self.assertEqual(last["history_colors"][-5:].tolist(), [-1, 1, -1, 1, -1])
        self.assertEqual(last["scalars"][4], 1)
        self.assertEqual(row.end.boundary("W").reward, 0)

    def test_exact_end_on_either_turn_uses_the_learners_sign(self):
        for color in ("B", "W"):
            for starter in ("B", "W"):
                for captures in (6, 7):
                    with self.subTest(color=color, starter=starter, captures=captures):
                        game = Game.from_fixture(dense(), to_play=starter, candidate_color=color,
                                                 captured_white=captures)
                        opponent = Mock(return_value=PASS)
                        referee = Mock()
                        episode = Episode(game, opponent, referee=referee)
                        episode.step(PASS, log_prob=-1., value=.2)
                        row = episode.cut(cap="wall_limit")
                        self.assertEqual(len(row.end.moves), 2)
                        self.assertEqual(row.end.moves[-1].color == color, starter != color)
                        opponent.assert_called_once()
                        referee.adjudicate.assert_not_called()
                        self.assertEqual(row.end.outcome.kind, "score")
                        lead = (6.5 - captures) * (1 if color == "W" else -1)
                        target, = batch_targets([row.segment], reward="log_margin")
                        self.assertAlmostEqual(target.value_targets[0], log_margin(lead))
                        self.assertEqual(row.end.boundary(color).reward, 1 if lead > 0 else -1)
                        with self.assertRaises(ValueError):
                            episode.step(0, log_prob=0., value=0.)
                        with self.assertRaises(ValueError):
                            value_inputs(row.end)

    def test_unplayable_inputs_and_partial_reply_are_rejected(self):
        for game in (Game.new(), Game.new(candidate_color="W", komi_halfpoints=1),
                     Game.new(candidate_color="B").play("B", 0), Game.new(candidate_color="B").fail("error")):
            with self.assertRaises(ValueError):
                Episode(game, lambda game: PASS)
        with self.assertRaises(ValueError):
            value_inputs(Game.new(candidate_color="W"))

    def test_cut_continues_same_game_cap_uses_the_last_board(self):
        episode = Episode(Game.new(candidate_color="B"), Mock(side_effect=[18, 19]))
        self.assertFalse(episode.observe()["history_valid"].any())
        episode.step(0, log_prob=-1, value=-.5)
        first = episode.cut()
        with self.assertRaises(ValueError):
            episode.cut()
        episode.step(1, log_prob=-2, value=.125)
        last = episode.cut(cap="game_wall_limit")
        self.assertEqual(first.segment.values, (-.5,))
        self.assertEqual(last.segment.values, (.125,))
        self.assertEqual(last.decisions[0].inputs["history_actions"][-2:].tolist(), [0, 18])
        self.assertEqual(last.end.status, "truncated")
        with self.assertRaises(ValueError):
            episode.observe()
        critic = Mock(side_effect=[.25, -.75])
        data = prepare_batch([first, last], reward="win_loss", critic=critic)
        self.assertEqual(data.value_targets.tolist(), [.25, -.75])
        self.assertEqual(data.actions.tolist(), [0, 1])
        self.assertEqual(data.old_log_probs.tolist(), [-1., -2.])
        for row, call in zip((first, last), critic.call_args_list, strict=True):
            expected = encode(row.end, history=64)
            for key, array in call.args[0].items():
                np.testing.assert_array_equal(array, expected[key])
        self.assertTrue(critic.call_args_list[0].args[0]["legal"][PASS])
        self.assertFalse(critic.call_args_list[1].args[0]["legal"].any())

    def test_recurrence_and_real_action_limit_wait_for_the_complete_reply(self):
        for color, limit in (("B", 800), ("W", 801)):
            for initial, actions, reason in ((ko_patches(), cap_actions()[:limit], "action_limit"),
                                             (ko_patches(True), CYCLE + ([PASS] if color == "W" else []),
                                              "recurrence")):
                with self.subTest(color=color, reason=reason):
                    game = prefix(Game.from_fixture(initial, candidate_color=color), actions[:-2])
                    reply = Mock(return_value=actions[-1])
                    episode = Episode(game, reply)
                    episode.step(actions[-2], log_prob=-1., value=.2)
                    reply.assert_called_once()
                    row = episode.cut(cap="wall_limit")
                    self.assertEqual((len(row.end.moves), row.end.pending_cap), (len(actions), reason))
                    self.assertEqual(row.end.position.to_play, color)
                    self.assertTrue(row.end.boundary(color).truncated)
                    saved = value_inputs(row.end)
                    self.assertFalse(saved["legal"].any())
                    self.assertEqual(saved["history_actions"][-16:].tolist(),
                                     ([-1] * 16 + actions)[-16:])
                    self.assertEqual(saved["scalars"][6:8].tolist(), [1, 1])

    def test_real_ending_precedes_cap_and_referee_adds_no_moves(self):
        game = prefix(Game.from_fixture(ko_patches(), candidate_color="W"), cap_actions()[:798])
        game = game.play("B", PASS)
        referee = Mock()
        referee.adjudicate.side_effect = empirical_score
        episode = Episode(game, Mock(side_effect=AssertionError("No reply due")), referee=referee)
        episode.step(PASS, log_prob=-1., value=0.)
        row = episode.cut()
        referee.adjudicate.assert_called_once()
        self.assertEqual(referee.adjudicate.call_args.args[0].moves, row.end.moves)
        self.assertEqual((len(row.end.moves), row.end.outcome.kind), (800, "empirical_score"))
        self.assertEqual(row.end.boundary("W").reward, 1)
        self.assertTrue(row.end.boundary("W").terminated)
        self.assertFalse(row.end.boundary("W").truncated)

    def test_unresolved_and_illegal_moves_invalidate_the_collection_before_critic_use(self):
        valid = Episode(Game.new(candidate_color="B"), lambda game: PASS)
        valid.step(0, log_prob=-1., value=.25)
        good = valid.cut()
        for color, action, reply, status in (("B", PASS, PASS, "unresolved"), ("B", 0, 0, "invalid"),
                                             ("W", 1, 1, "invalid"), ("W", None, -1, "invalid")):
            with self.subTest(color=color, action=action, reply=reply):
                episode = Episode(Game.new(candidate_color=color), lambda game: reply)
                if action is not None:
                    episode.step(action, log_prob=-2., value=.5)
                bad = episode.cut(cap="wall_limit")
                self.assertEqual(bad.end.status, status)
                critic = Mock(return_value=1.)
                with self.assertRaisesRegex(ValueError, "Invalid collection"):
                    prepare_batch([good, bad], reward="win_loss", critic=critic)
                critic.assert_not_called()

    def test_adapter_errors_preserve_the_failed_game(self):
        opponent = Mock(side_effect=TimeoutError())
        with self.assertRaises(EpisodeError) as failure:
            Episode(Game.new(candidate_color="W"), opponent)
        self.assertIsInstance(failure.exception.__cause__, TimeoutError)
        self.assertEqual(failure.exception.game.status, "invalid")
        self.assertFalse(failure.exception.game.moves)
        game = Game.new(candidate_color="B")
        episode = Episode(game, opponent)
        with self.assertRaises(EpisodeError):
            episode.step(1, log_prob=-1., value=0.)
        self.assertEqual(episode.game.status, "invalid")
        self.assertEqual(episode.game.moves[0].action, 1)
        referee = Mock()
        referee.adjudicate.side_effect = TimeoutError()
        episode = Episode(game, lambda game: PASS, referee=referee)
        with self.assertRaises(EpisodeError):
            episode.step(PASS, log_prob=-1., value=0.)
        self.assertEqual(episode.game.status, "invalid")
        self.assertEqual(len(episode.game.moves), 2)
        for prob, value in ((float("nan"), 0.), (.01, 0.), (-1., float("inf"))):
            episode = Episode(game, opponent)
            with self.assertRaises(ValueError):
                episode.step(1, log_prob=prob, value=value)
            self.assertEqual(episode.game.status, "invalid")
            self.assertFalse(episode.game.moves)
