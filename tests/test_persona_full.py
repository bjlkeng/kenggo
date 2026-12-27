from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from kenggo.canonical_data import digest
from kenggo.encoding import array_schema
from kenggo.learner import PopulationModel
from tools import persona_full as full
from tools import persona_full_data as data
from tools import persona_full_eval as scoring
from tools import persona_scratch_report as report


class FullDataTests(unittest.TestCase):
    def test_report_separates_seed_uncertainty_from_player_uncertainty(self):
        gains = np.broadcast_to(np.arange(3)[:, None, None, None], (3, 12, 5, 10))
        paired = report.over_seeds(gains)
        self.assertEqual(paired["seeds"], [0., 1., 2.])
        self.assertEqual(paired["ci"], [1., 1.])
        self.assertEqual(paired["better"], 60)
        self.assertAlmostEqual(paired["seed_ci"][1], 1 + 4.30265273 / np.sqrt(3))
        with self.assertRaises(ValueError):
            report.over_seeds(gains[:, :, :, :9])

    def test_report_rejects_a_reordered_cohort(self):
        games = [dict(rank=f"{12-i//50}k", player=i//10, game=i%10, moves=20) for i in range(600)]
        with self.assertRaisesRegex(ValueError, "Later games differ"):
            report.aggregate([games, games, list(reversed(games))], [])

    def test_join_respects_row_key_and_current_mover(self):
        games = [dict(source_url="a", actions=3, groups=["z", "x"], actions_by_color=[2, 1])]
        sample = SimpleNamespace(row_keys=[digest(["a", n]) for n in (2, 0, 1)],
                                 inputs=dict(scalars=np.array([[1], [1], [0]]), scalar_valid=np.ones((3, 1))))
        idx, names = data.groups_for_rows(sample, games)
        self.assertEqual(idx.tolist(), [names["z"], names["z"], names["x"]])
        sample.inputs["scalars"][1, 0] = 0
        with self.assertRaises(ValueError):
            data.groups_for_rows(sample, games)

    def test_fresh_directory_is_valid_but_a_later_checkpoint_is_not(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            full.check_new_round(directory, 0)
            (directory / "round-03.json").write_text("{}")
            with self.assertRaises(ValueError):
                full.check_new_round(directory, 1)

    def test_schedule_counts_every_mixed_batch_once(self):
        slots = [full.history_slot(i) for i in range(full.STEPS)]
        self.assertEqual([n for n in slots if n is not None], list(range(5150)))
        self.assertEqual(full.STEPS * full.BATCH, 12000768)

    def test_diagnostic_gives_game_sides_then_ranks_equal_weight(self):
        rows = [dict(source_rank_mover=k, source_url=g, mover='B') for k, g in
                [('6k', 'a'), ('6k', 'a'), ('6k', 'b'), ('1k', 'c'), ('1d', 'd')]]
        w = data.weighted_rows(SimpleNamespace(rows=rows, ranks=['6k', '1k']))
        np.testing.assert_allclose(w, [.125, .125, .25, .5, 0])


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
class FullPolicyTests(unittest.TestCase):
    @patch.object(full, "time", SimpleNamespace(time=lambda: full.DEADLINE - 600))
    def test_full_gradient_steps_change_only_the_requested_history(self):
        raw = {k: torch.as_tensor(np.zeros((60,)+dims, dtype=dtype), device="cuda")
               for k, (dtype, dims) in array_schema(64, rank_count=1).items()}
        raw["history_actions"].fill_(-1)
        raw["rank_valid"][:] = True
        raw["ranks"][:] = 4
        raw["legal"][:, [1, 50, 361]] = True
        x = full.encode(raw)
        i = torch.arange(60, device="cuda")
        x.update(local=i, player=i // 5 * 10 + 5 + i % 5, game=i*0, target=i*0+1)
        for kind in ("input", "output"):
            net = full.make_model(kind, full.SEEDS[0]).requires_grad_(False)
            net.inject.weight.normal_(0, .02)
            old = {k: v.clone() for k, v in net.state_dict().items()}
            initial = torch.nn.functional.cross_entropy(net(x), x["target"])
            z, trace = scoring.fit_embedding(net, x, True, 5)
            self.assertAlmostEqual(trace["loss"][0], initial.item(), places=5)
            self.assertLess(trace["loss"][-1], trace["loss"][0])
            self.assertTrue(all(torch.equal(v, old[k]) for k, v in net.state_dict().items()))
            with self.assertRaises(ValueError):
                scoring.profile_set(x, False, 40)
            if kind == "output":
                y = dict(x, target=x["target"].clone())
                y["target"][1:] = 361
                again, _ = scoring.fit_embedding(net, y, True, 5)
                torch.testing.assert_close(z[0], again[0])

    def test_masked_context_matches_reference_and_no_value_path(self):
        raw = {k: torch.as_tensor(np.zeros((6,)+dims, dtype=dtype), device="cuda")
               for k, (dtype, dims) in array_schema(64, rank_count=1).items()}
        raw["history_actions"].fill_(-1)
        raw["history_actions"][:, -1] = 361
        raw["history_colors"][:, -1] = -1
        raw["history_valid"][:, -1] = True
        raw["rank_valid"][:4] = True
        raw["ranks"][:] = 7
        raw["scalar_valid"][:, :12] = True
        raw["scalars"][:, 9] = 2
        raw["board"][:, 0, 0, 0] = True
        raw["legal"][:, 1:] = True
        torch.manual_seed(full.SEEDS[0])
        reference = PopulationModel(full.CONFIG).cuda().eval()
        expected, _ = reference(raw)
        x = full.encode(raw)
        self.assertEqual(x["rank"].tolist(), [7, 7, 7, 7, 0, 0])
        ids = torch.arange(6, device="cuda")
        for kind in full.KINDS:
            policy = full.make_model(kind, full.SEEDS[0])
            self.assertFalse(any("value" in n for n in policy.state_dict()))
            torch.testing.assert_close(policy(x), expected, atol=2e-5, rtol=1e-5)
            if kind == "population":
                continue
            with torch.no_grad():
                policy.inject.weight.normal_(0., .02)
            assigned = policy(x, policy.profiles(ids))
            torch.testing.assert_close(assigned[4:], policy(x)[4:])
            self.assertFalse(torch.equal(assigned[:4], policy(x)[:4]))
            loss = -assigned.log_softmax(1)[:, 361].mean()
            loss.backward()
            self.assertFalse(policy.profiles.weight.grad[4:].any())
            self.assertTrue(policy.profiles.weight.grad[:4].any())
