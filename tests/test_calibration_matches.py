from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import pickle
import random
import unittest
from unittest.mock import Mock, patch

from kenggo import calibration_matches as calibration
from kenggo.go import Game
from kenggo.learner import ModelConfig
from kenggo.matches import Decision, InfrastructureError, validate_schedule
from kenggo.rollout_search import SearchBudget, SearchMatchFactory, search_move
import test_baseline_matches as fixtures
import test_human_rank_matches as rank_fixtures
from test_rollout_search import prior


SETTINGS = {"width": 3, "depth": 1, "simulations": 3, "exploration_points": 12.0, "margin_points": 2.0}


class CalibrationPairTests(unittest.TestCase):
    def setUp(self):
        fixture = rank_fixtures.HumanRankMatchesTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.bind_model(ModelConfig(1, 16, True, 64, 16, target_rank_only=True))
        self.base, self.source, self.output = fixture.request, fixture.source, fixture.root / "pair"
        self.deadline = datetime.now(timezone.utc) + timedelta(hours=1)

    def test_all_kyu_use_same_rank_opponents_and_configurations_share_both_seeds(self):
        previous = deepcopy(self.base)
        for number in range(1, 13):
            rank = f"{number}k"
            baseline, _, _ = calibration.setup(self.base, rank, "raw", None, 326, self.source)
            schedule, factories, _ = calibration.setup(self.base, rank, "margin2", SETTINGS, 326, self.source)
            self.assertEqual(pickle.loads(pickle.dumps(factories)), factories)
            for panel in (baseline, schedule):
                self.assertEqual(panel["arm_profiles"][0]["conditioning_rank"], rank)
                self.assertEqual(panel["profiles"][0]["conditioning_rank"], rank)
                self.assertEqual([s["candidate_color"] for s in panel["slots"]], ["B", "W"])
            self.assertEqual([(s["candidate_seed"], s["opponent_seed"]) for s in baseline["slots"]],
                             [(s["candidate_seed"], s["opponent_seed"]) for s in schedule["slots"]])
        self.assertEqual(self.base, previous)
        reversed_pair, _, _ = calibration.setup(self.base, "3k", "raw", None, 327, self.source)
        self.assertEqual([(s["id"], s["candidate_color"]) for s in reversed_pair["slots"]],
                         [("s00000001", "W"), ("s00000000", "B")])
        for mutate in (lambda s: s["arm_profiles"][0].update(margin_points=0),
                       lambda s: s["profiles"][0].update(conditioning_rank="9k"),
                       lambda s: s["provenance"]["calibration"].update(seed=327),
                       lambda s: s["provenance"]["calibration"]["settings"].update(width=2)):
            changed = deepcopy(schedule)
            mutate(changed)
            with self.assertRaises(ValueError):
                validate_schedule(changed)

    def test_margin_threshold_in_mover_points_and_both_choices_replayed(self):
        policy = lambda g: prior((1, .5), (2, .3), (3, .2))
        game = Game.new().play("B", 40)
        choose = lambda g: {1: 4.0, 2: 5.5, 3: 2.0}[g.moves[-1].action]
        best, trace = search_move(game, policy, choose, SearchBudget(3, depth=1), random.Random(0))
        self.assertEqual((best, calibration.choose_for_margin(trace, 0), calibration.choose_for_margin(trace, 1.5),
                          calibration.choose_for_margin(trace, 2)), (2, 2, 2, 1))
        schedule, factories, _ = calibration.setup(self.base, "3k", "margin2", SETTINGS, 567, self.source)
        profile = schedule["arm_profiles"][0]
        receipt = {"network_calls": trace["policy_calls"], "action": 1,
                   "search": dict(trace, score_best_action=best, margin_points=2.0)}
        base_agent = Mock()
        base_agent.choose.return_value = Decision(best, trace["policy_calls"], 0.0, trace)
        with patch.object(SearchMatchFactory, "__call__", return_value=base_agent):
            agent = factories[calibration.POLICY](profile, 567)
            decision = agent.choose(game)
            self.assertEqual((decision.action, decision.search), (receipt["action"], receipt["search"]))
            agent.close()
            base_agent.close.assert_called_once()
            with self.assertRaises(InfrastructureError):
                factories[calibration.POLICY](dict(profile, sampling="unbound_rule"), 567)
        calibration.verify_decision(game, receipt, profile)
        for mutate in (lambda d: d.update(action=2), lambda d: d["search"].update(score_best_action=1),
                       lambda d: d["search"].update(margin_points=0)):
            changed = deepcopy(receipt)
            mutate(changed)
            with self.assertRaises(ValueError):
                calibration.verify_decision(game, changed, profile)
        _, greedy = search_move(game, policy, self.fail, SearchBudget(0), random.Random(0))
        self.assertEqual(calibration.choose_for_margin(greedy, 0), 1)

    def test_interrupted_replay_preserves_a_verified_game_and_other_slot_as_unresolved(self):
        def native(engine, record):
            if record["slot"]["candidate_color"] == "W":
                raise ValueError("fixture replay interruption")
            return {"snapshot": record["snapshot"], "actions": record["actual_actions"], "native_call": {"kind": "fixture"}}

        with (patch.object(calibration, "_source_identity", return_value=self.source),
              patch("kenggo.matches._Worker", fixtures.InlineWorker),
              patch("kenggo.matches._resolve_factory", return_value=fixtures.synthetic_factory),
              patch("kenggo.baseline_matches.RefereeFactory.__call__", lambda f: fixtures.SyntheticReferee(f.profile_sha256)),
              patch.object(calibration, "_native_prefix", side_effect=native)):
            result = calibration.play_pair(self.base, "8k", "raw", None, 345, self.source, self.output, self.deadline)
        self.assertEqual(result, json.loads((self.output / "result.json").read_text()))
        self.assertTrue(result["games"][0]["verified"])
        self.assertFalse(result["games"][0]["fault"])
        self.assertGreater(result["games"][0]["policy_calls"], 0)
        self.assertEqual(result["games"][1]["result"], "U")
        self.assertFalse(result["games"][1]["verified"])
        self.assertIsNotNone(result["games"][1]["sgf"])
        self.assertEqual(result["errors"][0]["stage"], "replay")
        self.assertEqual(json.loads((self.output / "partial-result.json").read_text())["games"], result["games"])
        saved = json.loads((self.output / "slots/s00000000.json").read_text())
        self.assertEqual(saved["authorization"], result["authorization"])
        self.assertEqual(saved["schedule"], result["schedule"])
        self.assertEqual({k: saved[k] for k in result["games"][0]}, result["games"][0])
        self.assertFalse((self.output / "slots/s00000001.json").exists())

    def test_expired_budget_retains_both_slots_and_cannot_repeat(self):
        with patch.object(calibration, "_source_identity", return_value=self.source), patch.object(calibration, "run_schedule") as run:
            args = (self.base, "6k", "margin2", SETTINGS, 345, self.source, self.output, datetime.now(timezone.utc))
            result = calibration.play_pair(*args)
            run.assert_not_called()
            self.assertEqual([g["result"] for g in result["games"]], ["U", "U"])
            with self.assertRaises(FileExistsError):
                calibration.play_pair(*args)
