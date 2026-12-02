"""Search evidence stays bound to the frozen game and to both control arms."""

from copy import deepcopy
import random
import unittest

from kenggo.go import Game
from kenggo.katago_human import ENGINE_CONTEXT
from kenggo.learned_agent import learned_agent_profile
from kenggo.rollout_panel import validate_panel, verify_trace
from kenggo.rollout_pilot import block_schedule
from kenggo.rollout_search import SearchBudget, search_move, search_profile
from test_rollout_search import artifacts, prior


def panel():
    def base(name):
        return learned_agent_profile(name, artifacts(), "12k", source_revision="a" * 40, panel="candidate")
    arms = [base("raw").data]
    for n in (0, 3, 6):
        arm = "greedy" if not n else f"mcts{n}"
        arms.append(search_profile(base(arm), SearchBudget(n), "b" * 64).data)
    human = {"family": "katago_human", "policy": "katago_human_raw_v1", "conditioning_rank": "12k",
             "engine_context": deepcopy(ENGINE_CONTEXT), "sampling": "humanPolicy_temperature_1",
             "pass": "raw_humanPolicy", "resignation": "never", "human_rank": None, "source_revision": "a" * 40}
    return {"purpose": "validation", "control_arm": "raw", "profiles": [human], "arm_profiles": arms,
            "referee_profile": {"sha256": "b"*64}}


class RolloutEvidenceTests(unittest.TestCase):
    def test_panel_keeps_opponent_clock_checkpoint_and_tree_rule_fixed(self):
        validate_panel(panel())
        for key, value in (("depth", 1), ("exploration_points", 25)):
            changed = panel()
            changed["arm_profiles"][-1]["search"][key] = value
            with self.assertRaises(ValueError):
                validate_panel(changed)
        changed = panel()
        changed["profiles"][0]["engine_context"]["opponent_rank"] = "1k"
        with self.assertRaises(ValueError):
            validate_panel(changed)
        changed = panel()
        changed["arm_profiles"][-1]["pins"]["checkpoint"] = "f"*64
        with self.assertRaises(ValueError):
            validate_panel(changed)

    def test_decisions_replay_scores_costs_and_each_imagined_move(self):
        game = Game.new()
        def policy(g):
            return prior(*[(i, 1/3) for i in range(len(g.moves)*3, len(g.moves)*3+3)])
        action, trace = search_move(game, policy, lambda g: float(g.moves[-1].action), SearchBudget(6), random.Random(7))
        decision = {"action": action, "search": trace, "network_calls": trace["policy_calls"]}
        profile = panel()["arm_profiles"][-1]
        verify_trace(game, decision, profile)
        for key in ("policy_calls", "score_queries", "simulations"):
            changed = deepcopy(decision)
            changed["search"][key] += 1
            with self.assertRaises(ValueError):
                verify_trace(game, changed, profile)
        for key in ("visits", "mean_score"):
            changed = deepcopy(decision)
            changed["search"]["candidates"][0][key] += 1
            with self.assertRaises(ValueError):
                verify_trace(game, changed, profile)
        changed = deepcopy(decision)
        line = changed["search"]["trajectories"][0]["actions"]
        line[1] = line[0]
        with self.assertRaises(ValueError):
            verify_trace(game, changed, profile)

    def test_block_projection_keeps_full_matched_sets_and_original_ids(self):
        slots = [{"id": f"{b}-{arm}-{color}", "block_id": str(b)} for b in range(2)
                 for arm in ("raw", "search") for color in ("B", "W")]
        schedule = {"slots": slots, "seed": 3}
        self.assertEqual(block_schedule(schedule, "1"), {"slots": slots[4:], "seed": 3})
        self.assertEqual(len(schedule["slots"]), 8)
        with self.assertRaises(ValueError):
            block_schedule(schedule, "2")
