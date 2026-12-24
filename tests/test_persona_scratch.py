"""Checks for the isolated input-conditioning comparison."""

import unittest

import numpy as np
import torch

from kenggo.encoding import array_schema
from tools import persona_scratch as experiment
from tools import persona_scratch_eval as evaluation


class ScratchData(unittest.TestCase):
    def test_normalizer_ignores_later_and_new_histories(self):
        rows = dict(scalars=np.ones((4, 16)), scalar_valid=np.ones((4, 16), bool),
                    game=np.array([0, 34, 35, 0]), player=np.array([0, 114, 4, 5]))
        rows["scalars"][:, 5] = [10, 20, 100, 200]
        rows["scalar_valid"][:, 9:] = False
        norm = experiment.normalizer(rows)
        self.assertEqual(norm["mean"][5], 15)
        self.assertEqual(norm["scale"][5], 5)
        self.assertEqual(norm["count"][10], 0)

    def test_adaptation_prefix_and_same_rank_rotation(self):
        player = np.repeat(np.arange(120), 40)
        game = np.tile(np.arange(40), 120)
        for n in [5, 10, 20, 40]:
            indices = experiment.sample_history(player, game, n, 17)
            self.assertEqual(indices.shape, (17, 120))
            np.testing.assert_array_equal(player[indices], np.tile(np.arange(120), (17, 1)))
            self.assertLess(game[indices].max(), n)
        for i in range(120):
            j = experiment.shifted(i)
            self.assertEqual(i // 5, j // 5)
            self.assertNotEqual(i, j)

    def test_summary_uses_equal_games_and_checks_earlier_alignment(self):
        players = np.repeat([i for i in range(120) if i % 10 >= 5], 10)
        lengths = np.tile([3, 7], 300)
        source = [dict(player=int(i), rank=f"{12-i//10}k", game=j%10, moves=int(n),
                       metrics=dict(correct=[3, .5], default=[4, .5]))
                  for j, (i, n) in enumerate(zip(players, lengths))]
        rows = dict(player=np.repeat(players, lengths), game=np.repeat(np.arange(600) % 10, lengths),
                    scalars=np.zeros((3000, 16)))
        rows["scalars"][:, 5] = np.tile([0, 60, 180, 0, 1, 2, 60, 61, 180, 181], 300)
        scores = {k: np.ones((3000, 2)) * [3, .5] for k in ["population", "extra"]}
        for name in evaluation.METHODS:
            for suffix in ("_correct40", "_default", "_rotated40"):
                scores[name + suffix] = scores["population"].copy()
        scores["input_correct40"][:, 0] = np.repeat(lengths, lengths)
        indices = np.arange(3000)
        games = evaluation.game_scores(rows, scores, indices, source)
        s = evaluation.summarize(games)
        self.assertEqual(s["metrics"]["input_correct40"]["nll"], 5)
        self.assertAlmostEqual(s["metrics"]["input_correct40"]["pooled"], 5.8)
        self.assertEqual(s["pairs"]["input"]["population"]["mean"], -2)
        self.assertEqual([p["moves"] for p in s["phases"]["population"]], [1200, 900, 900])
        source[0]["moves"] += 1
        with self.assertRaises(ValueError):
            evaluation.game_scores(rows, scores, indices, source)

    def test_paired_scores_depend_on_profiles_not_game_length(self):
        paired = np.tile([1., 2., 3., 4., 5.], (12, 1))
        summary = experiment.paired(paired)
        self.assertEqual(summary["mean"], 3)
        self.assertEqual(summary["better"], 60)
        self.assertLess(summary["ci"][0], 3)
        self.assertGreater(summary["ci"][1], 3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for policy checks")
class ScratchGPU(unittest.TestCase):
    def test_shared_start_legal_moves_embedding_gradients_and_value_isolation(self):
        raw = {k: np.zeros((4,) + dims, dtype=dtype) for k, (dtype, dims) in array_schema(64).items()}
        raw["history_actions"].fill(-1)
        raw["board"][:, 1, 10, 4] = True
        raw["legal"][:, [1, 52, 361]] = True
        raw["rank_valid"][:, 0] = True
        raw["ranks"][:, 0] = 3
        raw["scalar_valid"][:, :9] = True
        raw["history_actions"][:, -1] = 194
        raw["history_valid"][:, -1] = True
        raw["history_colors"][:, -1] = -1
        inputs = experiment.encode({k: torch.as_tensor(v, device="cuda") for k, v in raw.items()})
        ids = torch.arange(4, device="cuda")
        ref = experiment.new_policy("population")
        self.assertFalse(any("value" in k for k in ref.state_dict()))
        original = ref(inputs)
        self.assertTrue(original.is_cuda)
        inputs["previous"] = torch.full((4, 1), 194, device="cuda")
        inputs["ply"] = torch.full((4,), 1, device="cuda")
        features, frozen = evaluation.readout_features(ref, inputs)
        torch.testing.assert_close(original, frozen)
        self.assertEqual(tuple(features.shape), (4, 362, 144))
        self.assertTrue(torch.isfinite(features).all())
        torch.testing.assert_close(features[:, :, -2], original.masked_fill(~inputs["legal"], 0) * .25)
        self.assertTrue((features[:, 361, -1] == 1).all())
        torch.manual_seed(experiment.SEED)
        baseline = experiment.PopulationModel(experiment.CONFIG).to("cuda", memory_format=torch.channels_last)
        raw["ranks"] = raw["ranks"][:, :1]
        raw["rank_valid"] = raw["rank_valid"][:, :1]
        without_profile, _ = baseline({k: torch.as_tensor(v, device="cuda") for k, v in raw.items()})
        torch.testing.assert_close(original, without_profile, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(torch.isfinite(original), inputs["legal"]))
        for kind in ("input", "output"):
            model = experiment.new_policy(kind)
            self.assertFalse(any("value" in k for k in model.state_dict()))
            z = model.profiles(ids)
            torch.testing.assert_close(model(inputs, z), original)
            with torch.no_grad():
                model.inject.weight.normal_(0, .02)
            torch.testing.assert_close(model(inputs), original)
            model.requires_grad_(False)
            before = {k: v.clone() for k, v in model.state_dict().items()}
            z = z.detach().requires_grad_()
            out = model(inputs, z)
            self.assertFalse(torch.equal(out[0], out[1]))
            loss = -out.log_softmax(1)[0, 1]
            loss.backward()
            self.assertTrue(z.grad[0].abs().sum() > 0)
            self.assertFalse(z.grad[1:].any())
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
