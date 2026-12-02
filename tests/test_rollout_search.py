"""Bounded lookahead, mover perspective, rules boundaries and inference contracts."""

from dataclasses import replace
import math
import random
import unittest
from unittest.mock import Mock, patch

import torch

from go_fixtures import CYCLE, dense, ko_patches
from kenggo.encoding import RANKS
from kenggo.go import Game, PASS
from kenggo.katago_referee import RefereeError
from kenggo.learned_agent import LearnedArtifacts, learned_agent_profile
from kenggo.learner import ModelConfig
from kenggo.matches import InfrastructureError
from kenggo.rollout_search import (OneVisitScorer, RankedPolicy, SearchBudget, SearchMatchFactory,
                                   decision_rng, search_move, search_profile)


def prior(*options):
    weights = [0.] * (PASS + 1)
    for action, probability in options:
        weights[action] = probability
    return weights


def artifacts():
    return LearnedArtifacts("unused", "a"*64, "unused", "b"*64, "c"*64, "unused", "d"*64, "e"*64,
                            ModelConfig(history_input=64, history=16, target_rank_only=True))


class RolloutTreeTests(unittest.TestCase):
    def test_root_shortlist_score_sign_ties_and_greedy(self):
        for root, expected in ((Game.new(), 1), (Game.new().play("B", 20), 0)):
            policy = lambda g: prior((0, .35), (1, .31), (2, .31), (3, .03))
            def score(game):
                return [25., -3., -3., -50.][game.moves[-1].action]
            action, trace = search_move(root, policy, score, SearchBudget(3, depth=1), random.Random(3))
            self.assertEqual(action, expected)
            self.assertEqual([e["action"] for e in trace["candidates"]], [0, 1, 2])
            self.assertEqual([e["visits"] for e in trace["candidates"]], [1, 1, 1])
            self.assertAlmostEqual(trace["prior_mass"], .97)
            self.assertEqual((trace["policy_calls"], trace["score_queries"]), (1, 3))
            greedy, unsearched = search_move(root, policy, self.fail, SearchBudget(0), random.Random(3))
            self.assertEqual((greedy, unsearched["score_queries"], unsearched["trajectories"]), (0, 0, []))
            self.assertIsNone(unsearched["candidates"][0]["mean_score"])

    def test_opponent_node_grows_and_favors_its_own_score(self):
        for root, best_reply in ((Game.new(), 5), (Game.new().play("B", 20), 6)):
            start = len(root.moves)
            def policy(game):
                return prior((3, 1.)) if len(game.moves) == start else prior((5, .5), (6, .5))
            def white(game):
                return 30. if game.moves[-1].action == 5 else -30.
            _, trace = search_move(root, policy, white, SearchBudget(12, width=2, depth=2, exploration_points=0),
                                   random.Random(3))
            played = [sample["actions"][1] for sample in trace["trajectories"]]
            self.assertEqual(set(played), {5, 6})
            self.assertTrue(all(move == best_reply for move in played[3:]))
            self.assertEqual([sample["tree_plies"] for sample in trace["trajectories"]], [1] + [2]*11)
            self.assertEqual((trace["policy_calls"], trace["score_queries"]), (2, 2))

    def test_budgets_share_initial_simulations_and_each_root_starts_fresh(self):
        root = Game.new().play("B", 10)
        def policy(game):
            first = 20 + 3 * len(game.moves)
            return prior((first, .5), (first + 1, .3), (first + 2, .2))
        def score(game):
            return float(sum(m.action for m in game.moves) % 9)
        def run(budget):
            return search_move(root, policy, score, SearchBudget(budget), decision_rng(83, root))
        snapshot = root.snapshot
        small, large = run(3), run(12)
        self.assertEqual(small[1]["trajectories"], large[1]["trajectories"][:3])
        self.assertEqual(large, run(12))
        self.assertEqual(sum(e["visits"] for e in large[1]["candidates"]), 12)
        self.assertEqual([len(t["actions"]) for t in large[1]["trajectories"]], [3]*12)
        self.assertEqual(root.snapshot, snapshot)
        self.assertNotEqual(decision_rng(83, root).random(), decision_rng(83, root.play("W", 7)).random())

    def test_two_pass_certificate_and_unresolved_prepass_proxy(self):
        exact = Game.from_fixture(dense()).play("B", PASS)
        policy = lambda game: prior((PASS, 1.))
        budget = SearchBudget(3)
        _, trace = search_move(exact, policy, self.fail, budget, random.Random(8))
        self.assertEqual((trace["exact_leaves"], trace["prepass_estimates"], trace["score_queries"]), (3, 0, 0))
        self.assertEqual(trace["candidates"][0]["mean_score"], 6.5)

        root = Game.new()
        observed = []
        def estimate(state):
            observed.append(state)
            return -4.
        action, trace = search_move(root, policy, estimate, budget, random.Random(8))
        self.assertEqual((action, trace["exact_leaves"], trace["prepass_estimates"], trace["score_queries"]),
                         (PASS, 0, 3, 1))
        self.assertEqual(observed, [root.play("B", PASS)])
        self.assertEqual(trace["candidates"][0]["mean_score"], 4.)
        self.assertTrue(all(t["actions"] == [PASS, PASS] for t in trace["trajectories"]))

    def test_recurrence_truncation_uses_the_complete_saved_prefix(self):
        root = Game.from_fixture(ko_patches(True), candidate_color="B")
        for action in CYCLE[:-1]:
            root = root.play(root.position.to_play, action)
        observed = []
        def scorer(game):
            observed.append(game)
            return -9.
        _, trace = search_move(root, lambda game: prior((CYCLE[-1], 1.)), scorer,
                               SearchBudget(3), random.Random(8))
        self.assertEqual(trace["truncated_estimates"], 3)
        self.assertEqual((observed[0].status, observed[0].pending_cap), ("truncated", "recurrence"))
        self.assertEqual([m.action for m in observed[0].moves], CYCLE)
        self.assertEqual(trace["candidates"][0]["mean_score"], -9.)
        self.assertEqual(root.status, "playing")

    def test_invalid_limits_priors_and_scores_rejected(self):
        root = Game.new().play("B", 0)
        for args in [(2,), (True,), (1025,), (3, 0), (3, 3, 0), (3, 3, 3, math.nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                SearchBudget(*args)
        for weights in ([], prior((1, -.1), (2, 1.1)), prior((0, .01), (PASS, .99)), prior((0, math.nan))):
            with self.subTest(weights=weights[:3]), self.assertRaises(ValueError):
                search_move(root, lambda g: weights, self.fail, SearchBudget(0), random.Random())
        with self.assertRaisesRegex(ValueError, "finite"):
            search_move(root, lambda g: prior((1, 1.)), lambda g: math.inf, SearchBudget(1, 1, 1), random.Random())


class RolloutAdapterTests(unittest.TestCase):
    def test_ranked_policy_encodes_only_current_rank_missing_clocks_and_imagined_moves(self):
        client = Mock(artifacts=artifacts())
        def predict(inputs):
            client.latest = inputs
            return torch.zeros((1, PASS + 1)).masked_fill(~inputs["legal"], -math.inf), torch.zeros(1)
        client.predict_raw_batch.side_effect = predict
        policy = RankedPolicy(client, "12k")
        game = Game.new().play("B", 10)
        for action in (20, PASS):
            distribution = policy(game)
            inputs = client.latest
            self.assertEqual(inputs["ranks"].tolist(), [[RANKS.index("12k") + 1, 0]])
            self.assertEqual(inputs["rank_valid"].tolist(), [[True, False]])
            self.assertFalse(inputs["scalar_valid"][0, 9:].any())
            self.assertEqual(inputs["history_actions"][inputs["history_valid"]].tolist(), [m.action for m in game.moves])
            self.assertEqual(distribution[10], 0.)
            game = game.play(game.position.to_play, action)
        with self.assertRaises(ValueError):
            RankedPolicy(Mock(artifacts=replace(artifacts(), model_config=ModelConfig())), "12k")

    def test_one_visit_reads_white_root_score_even_without_child_moves(self):
        referee = Mock()
        referee.settings = {"limits": {"nodes": 100, "cpu_seconds": 30, "wall_seconds": 30,
                                       "request_bytes": 65536, "response_bytes": 65536, "stderr_bytes": 65536}}
        game = Game.new().play("B", 0)
        def response(kind, request, budget, evidence, nodes):
            self.assertEqual(kind, "analysis")
            self.assertTrue(request["id"].startswith(game.snapshot + ":"))
            self.assertEqual((request["maxVisits"], nodes, budget.limits["nodes"]), (1, 1, 1))
            self.assertEqual((request["initialPlayer"], request["moves"]), ("B", [["B", "A19"]]))
            return {"id": request["id"], "turnNumber": 1, "isDuringSearch": False, "moveInfos": [],
                    "rootInfo": {"currentPlayer": "W", "visits": 1, "scoreLead": -12.5}}
        referee._call.side_effect = response
        scorer = OneVisitScorer(referee)
        self.assertEqual(scorer(game), -12.5)
        for key, value in (("currentPlayer", "B"), ("visits", True), ("scoreLead", math.nan)):
            def invalid(*args):
                answer = response(*args)
                answer["rootInfo"][key] = value
                return answer
            referee._call.side_effect = invalid
            with self.subTest(key=key), self.assertRaises(RefereeError):
                scorer(game)
        referee._call.side_effect = lambda *args: dict(response(*args), turnNumber=0)
        with self.assertRaises(RefereeError):
            scorer(game)
        with self.assertRaises(ValueError):
            scorer(Game.new(komi_halfpoints=1))

    def test_factory_binds_original_checkpoint_search_and_scorer(self):
        bundle, revision, pin = artifacts(), "0"*40, "9"*64
        base = learned_agent_profile("greedy", bundle, "12k", source_revision=revision, panel="candidate")
        factory = SearchMatchFactory(bundle, revision, Mock(profile_sha256=pin))
        profile = search_profile(base, SearchBudget(0), pin).data
        self.assertEqual(profile["pins"]["checkpoint"], base.data["pins"]["checkpoint"])
        for changed in (dict(profile, sampling="legal_policy_temperature_1"),
                        dict(profile, search={**profile["search"], "simulations": 3}),
                        dict(profile, pins={**profile["pins"], "scorer": "8"*64})):
            with self.assertRaises(InfrastructureError):
                factory(changed, 10)
        with patch("kenggo.rollout_search.LearnedPolicy.load", return_value=Mock(artifacts=bundle)) as load:
            agent = factory(profile, 10)
            factory.referee_factory.assert_not_called()
            agent.close()
            load.return_value.close.assert_called_once()
            broken = search_profile(base, SearchBudget(3), pin).data
            factory.referee_factory.return_value.profile.sha256 = "7"*64
            with self.assertRaises(InfrastructureError):
                factory(broken, 10)
            factory.referee_factory.return_value.close.assert_called_once()
            self.assertEqual(load.return_value.close.call_count, 2)


if __name__ == "__main__":
    unittest.main()
