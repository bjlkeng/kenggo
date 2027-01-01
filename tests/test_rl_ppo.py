import math
import unittest

import torch

from kenggo.go import Game, PASS
from kenggo.rl_ppo import ppo_loss, prepare_batch, sample_actions, verify_actions
from kenggo.rl_rollout import Episode
from go_fixtures import dense


def two_moves(probs):
    logits = torch.full((len(probs), PASS + 1), 1000.)
    legal = torch.zeros_like(logits, dtype=torch.bool)
    legal[:, [0, PASS]] = True
    for i, p in enumerate(probs):
        logits[i, 0] = math.log(p)
        logits[i, PASS] = math.log(1 - p)
    return logits, legal


class PolicyTests(unittest.TestCase):
    def test_reproducible_legal_sampling_and_probability_checks(self):
        logits, legal = two_moves([.25] * 80)
        logits.requires_grad_()
        legal[0, 0] = False

        def draw():
            return sample_actions(logits, legal, generator=torch.Generator().manual_seed(29))

        actions, old = draw()
        self.assertEqual(actions.tolist(), draw()[0].tolist())
        self.assertEqual(actions[0], PASS)
        self.assertEqual(old[0], 0.)
        self.assertEqual(set(actions.tolist()), {0, PASS})
        self.assertFalse(old.requires_grad)
        for a, logp in zip(actions[1:], old[1:], strict=True):
            self.assertAlmostEqual(logp.item(), math.log(.25 if a == 0 else .75), places=6)
        verify_actions(logits, legal, stored_legal=legal.clone(), actions=actions, old_log_probs=old)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            verify_actions(logits, legal, stored_legal=legal, actions=actions, old_log_probs=old - .01)
        changed = legal.clone()
        changed[1, 7] = True
        with self.assertRaisesRegex(ValueError, "mask changed"):
            verify_actions(logits, legal, stored_legal=changed, actions=actions, old_log_probs=old)
        for bad in (-1, 1, PASS + 1):
            with self.assertRaisesRegex(ValueError, "legal learner action"):
                verify_actions(logits, legal, stored_legal=legal,
                               actions=actions.clone().fill_(bad), old_log_probs=old)

    def test_no_distribution_on_caps_or_nonfinite_legal_scores(self):
        logits, legal = two_moves([.25])
        generator = torch.Generator().manual_seed(3)
        for mask in (torch.zeros_like(legal), legal.float(), legal[:, :-1]):
            with self.assertRaises(ValueError):
                sample_actions(logits, mask, generator=generator)
        for bad in (math.inf, math.nan, -math.inf):
            logits[0, 0] = bad
            with self.assertRaises(ValueError):
                sample_actions(logits, legal, generator=generator)

    def test_positive_and_negative_advantages_clip_only_the_improving_direction(self):
        logits, legal = two_moves([.75, .25, .25, .75])
        logits.requires_grad_()
        values = torch.tensor([2., 1., 0., -1.], requires_grad=True)
        advantages = torch.tensor([1., -1., 1., -1.], requires_grad=True)
        old = torch.full((4,), math.log(.5), requires_grad=True)
        targets = torch.zeros(4, requires_grad=True)
        loss = ppo_loss(logits, values, legal=legal, actions=torch.zeros(4, dtype=torch.long),
                        old_log_probs=old, advantages=advantages, value_targets=targets, entropy_weight=0)
        self.assertAlmostEqual(loss.policy.item(), -(1.2 - .8 + .5 - 1.5) / 4)
        self.assertAlmostEqual(loss.value.item(), 1.5)
        self.assertAlmostEqual(loss.total.item(), .9)
        self.assertAlmostEqual(loss.clip_fraction.item(), 1.)
        self.assertAlmostEqual(loss.approx_kl.item(), -.5 * math.log(.75))
        self.assertAlmostEqual(loss.entropy.item(), -.75 * math.log(.75) - .25 * math.log(.25))
        loss.total.backward()
        torch.testing.assert_close(logits.grad[:, 0], torch.tensor([0., 0., -.09375, .09375]))
        torch.testing.assert_close(values.grad, values.detach() / 4)
        for fixed in (old, targets, advantages):
            self.assertIsNone(fixed.grad)

    def test_entropy_gradient_uses_only_legal_actions_including_pass(self):
        logits, legal = two_moves([.2])
        logits[~legal] = -torch.inf
        logits.requires_grad_()
        loss = ppo_loss(logits, torch.zeros(1), legal=legal, actions=torch.tensor([0]),
                        old_log_probs=torch.tensor([math.log(.2)]), advantages=torch.zeros(1),
                        value_targets=torch.zeros(1))
        self.assertAlmostEqual(loss.total.item(), -.01 * loss.entropy.item())
        loss.total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertFalse(logits.grad[~legal].any())
        self.assertLess(logits.grad[0, 0], 0)
        self.assertGreater(logits.grad[0, PASS], 0)

    def test_reject_broadcasting_nonfinite_values_and_ratio_overflow(self):
        logits, legal = two_moves([.25, .5])
        inputs = dict(legal=legal, actions=torch.zeros(2, dtype=torch.long),
                      old_log_probs=torch.full((2,), -1.), advantages=torch.ones(2),
                      values=torch.zeros(2), value_targets=torch.zeros(2))
        for name in ("old_log_probs", "advantages", "values", "value_targets"):
            for bad in (torch.zeros(2, 1), torch.tensor([0., math.nan])):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ppo_loss(logits, **{**inputs, name: bad})
        for change in (dict(clip=1), dict(value_weight=-1), dict(entropy_weight=math.inf),
                       dict(old_log_probs=torch.full((2,), -1000.))):
            with self.assertRaises(ValueError):
                ppo_loss(logits, **{**inputs, **change})


class CollectionTests(unittest.TestCase):
    def test_identical_advantages_do_not_invent_a_policy_signal(self):
        rows = []
        for _ in range(11):
            episode = Episode(Game.from_fixture(dense(), candidate_color="W"), lambda game: PASS)
            episode.step(PASS, log_prob=-1., value=.9)
            rows.append(episode.cut())
        data = prepare_batch(rows, reward="win_loss")
        self.assertFalse(data.advantages.any())
        self.assertTrue((data.value_targets == 1).all())

    def test_double_precision_policy_round_trips_through_float32_storage(self):
        episode = Episode(Game.new(candidate_color="B"), lambda game: PASS)
        legal = torch.from_numpy(episode.observe()["legal"])[None, :]
        logits = torch.zeros_like(legal, dtype=torch.float64)
        actions, old = sample_actions(logits, legal, generator=torch.Generator().manual_seed(11))
        episode.step(actions.item(), log_prob=old.item(), value=0.)
        data = prepare_batch([episode.cut()], reward="win_loss", critic=lambda obs: .25)
        verify_actions(logits, legal, stored_legal=data.inputs["legal"],
                       actions=data.actions, old_log_probs=data.old_log_probs)

    def test_scripted_policy_to_scored_games_gae_and_clipped_loss(self):
        generator = torch.Generator().manual_seed(7)
        rollouts = []
        for color in ("B", "W"):
            game = Game.from_fixture(dense(), candidate_color=color)
            episode = Episode(game, lambda game: PASS)
            legal = torch.from_numpy(episode.observe()["legal"])[None, :]
            logits = torch.zeros_like(legal, dtype=torch.float32)
            logits[0, PASS] = 50.
            actions, log_probs = sample_actions(logits, legal, generator=generator)
            episode.step(actions.item(), log_prob=log_probs.item(), value=0.)
            rollouts.append(episode.cut())
        data = prepare_batch(rollouts, reward="win_loss")
        self.assertEqual(data.value_targets.tolist(), [-1., 1.])
        self.assertEqual(data.advantages.tolist(), [-1., 1.])
        self.assertEqual(data.actions.tolist(), [PASS, PASS])
        self.assertEqual(data.inputs["history_valid"].sum(1).tolist(), [0, 1])
        legal = data.inputs["legal"]
        logits = torch.zeros_like(legal, dtype=torch.float32)
        logits[:, PASS] = 50.
        verify_actions(logits, legal, stored_legal=legal, actions=data.actions, old_log_probs=data.old_log_probs)
        loss = ppo_loss(logits, torch.zeros(2), legal=legal, actions=data.actions,
                        old_log_probs=data.old_log_probs, advantages=data.advantages,
                        value_targets=data.value_targets)
        self.assertEqual((loss.approx_kl.item(), loss.clip_fraction.item()), (0., 0.))
        self.assertEqual(loss.policy.item(), 0.)
        self.assertEqual(loss.value.item(), 1.)
        one = prepare_batch(rollouts[:1], reward="log_margin")
        self.assertEqual(one.advantages.tolist(), [0.])
        self.assertLess(one.value_targets.item(), 0)
