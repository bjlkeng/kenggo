import copy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch

from kenggo import human_rank_matches as worker
from kenggo.checkpoints import file_hash, save_json
from kenggo.learner import ModelConfig
from kenggo.matches import validate_schedule
from kenggo import matches
from kenggo.match_statistics import summarize

import test_baseline_matches as fixtures


class HumanRankMatchesTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.BaselineMatchTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture, self.root = fixture, fixture.root
        artifact = self.bind_model(ModelConfig(1, 16, True, 64, 16))
        self.request = {"schema": worker.SCHEMA, "phase": "sample", "rank": "6k", "pairs": 2,
                       "seed": 202611301, "bootstrap_seed": 202611302, "source_revision": fixtures.SOURCE["commit"],
                       "learned_artifacts": artifact, "human_profile": fixture.refs["human_profile"],
                       "referee_profile": fixture.refs["referee_profile"], "human_paths": fixture.paths["human"],
                       "referee_paths": fixture.paths["referee"],
                       "human_budget": fixture.config["parameters"]["human_budget"],
                       "match_limits": fixture.config["parameters"]["match_limits"],
                       "runner_budget": {"cpu_seconds": 600, "wall_seconds": 600, "output_bytes": 16 * 1024**2}}
        self.source = {"commit": fixtures.SOURCE["commit"], "patch_sha256": sha256(b"").hexdigest()}
        source = patch.object(worker, "_source_identity", return_value=self.source)
        source.start()
        self.addCleanup(source.stop)

    def bind_model(self, model):
        fixture = self.fixture
        config = json.loads(Path(fixture.refs["conditioned_config"]["path"]).read_text())
        config["parameters"]["model"] = model.to_dict()
        fixture.save_ref("conditioned_config", config)
        artifact = fixture.artifacts["conditioned"]
        artifact.update(model_config=model.to_dict(), config_sha256=fixture.refs["conditioned_config"]["sha256"])
        fixture.save_ref("conditioned_checkpoint", {"config_sha256": artifact["config_sha256"],
                         "provenance_sha256": artifact["provenance_sha256"]})
        artifact["checkpoint_sha256"] = fixture.refs["conditioned_checkpoint"]["sha256"]
        return artifact

    def schedule(self):
        return worker.prepare_schedule(self.request)

    def invoke(self, output="result", deadline=None):
        deadline = deadline or (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        return worker.run_one_rank(self.request, self.schedule(), self.root / output, deadline)

    def synthetic(self):
        with patch("kenggo.matches._Worker", fixtures.InlineWorker), \
             patch("kenggo.matches._resolve_factory", return_value=fixtures.synthetic_factory), \
             patch.object(worker.RefereeFactory, "__call__", lambda factory: fixtures.SyntheticReferee(factory.profile_sha256)), \
             patch("kenggo.learned_agent.LearnedPolicy.load", side_effect=AssertionError("Loaded production model")):
            return self.invoke()

    def test_diagonal_schedule_pins_history_rank_context_and_color_pairs(self):
        schedule = self.schedule()
        self.assertEqual(schedule, self.schedule())
        self.assertEqual(schedule["scope"], "human_rank")
        self.assertEqual(len(schedule["slots"]), 4)
        candidate, opponent = schedule["arm_profiles"][0], schedule["profiles"][0]
        self.assertEqual(candidate["history"], 16)
        self.assertEqual(candidate["model"]["history_input"], 64)
        self.assertEqual(candidate["conditioning_rank"], opponent["conditioning_rank"])
        self.assertEqual(candidate["conditioning_rank"], "6k")
        self.assertEqual(opponent["family"], "katago_human")
        self.assertEqual(schedule["context"]["opponent_rank"], "unknown")
        self.assertEqual(opponent["engine_context"]["opponent_rank"], "same_as_profile")
        self.assertIsNone(candidate["human_rank"])
        self.assertIsNone(opponent["human_rank"])
        self.assertEqual([s["candidate_color"] for s in schedule["slots"]], ["B", "W", "W", "B"])
        self.assertEqual(len({(s["candidate_seed"], s["opponent_seed"]) for s in schedule["slots"]}), 2)
        _, factories, referee, _ = worker._components(self.request)
        self.assertEqual(pickle.loads(pickle.dumps(factories)), factories)
        self.assertEqual(pickle.loads(pickle.dumps(referee)), referee)

    def test_fixed_panel_keeps_the_opponent_profile_and_context_across_ranks(self):
        self.request["schema"] = worker.FIXED_12K_SCHEMA
        with self.assertRaisesRegex(ValueError, "target-only"):
            self.schedule()
        self.bind_model(ModelConfig(1, 16, True, 64, 16, target_rank_only=True))
        schedules = [worker.prepare_schedule(dict(self.request, rank=r)) for r in ("12k", "6k", "1k")]
        for rank, schedule in zip(("12k", "6k", "1k"), schedules, strict=True):
            self.assertEqual(schedule["arm_profiles"][0]["conditioning_rank"], rank)
            self.assertEqual(schedule["profiles"], schedules[0]["profiles"])
            self.assertEqual(schedule["profiles"][0]["conditioning_rank"], "12k")
            self.assertEqual(schedule["profiles"][0]["engine_context"]["opponent_rank"], "same_as_profile")
        for field, wrong in (("opponent_rank", "unknown"), ("main_time_seconds", 30)):
            altered = copy.deepcopy(schedules[1])
            altered["profiles"][0]["engine_context"][field] = wrong
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "reference context"):
                validate_schedule(altered)
            with self.assertRaisesRegex(ValueError, "reference context"):
                summarize(altered, {}, bootstrap_seed=1)

    def test_wrong_scope_rank_history_and_nonraw_play_are_rejected_by_execution_and_statistics(self):
        schedule = self.schedule()
        for mutate in (
            lambda s: s.update(scope="setup"),
            lambda s: s.update(scope="full"),
            lambda s: s.update(purpose="confirmation"),
            lambda s: s.update(purpose="final"),
            lambda s: s["profiles"][0].update(conditioning_rank="5k"),
            lambda s: s["arm_profiles"][0].update(history=8),
            lambda s: s["arm_profiles"][0].update(human_rank="6k"),
            lambda s: s["profiles"][0].update(sampling="search_policy"),
        ):
            changed = copy.deepcopy(schedule)
            mutate(changed)
            with self.subTest(change=changed), self.assertRaises(ValueError):
                validate_schedule(changed)
            if changed["scope"] == "human_rank":
                with self.assertRaises(ValueError):
                    summarize(changed, {}, bootstrap_seed=1)

    def test_changed_request_schedule_and_engine_artifacts_fail_before_play(self):
        for field, value in (("rank", "13k"), ("phase", "confirmation"), ("pairs", True)):
            changed = copy.deepcopy(self.request)
            changed[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                worker.prepare_schedule(changed)
        changed = copy.deepcopy(self.request)
        changed["learned_artifacts"]["model_config"]["history"] = 8
        with self.assertRaises(ValueError):
            worker.prepare_schedule(changed)
        schedule = self.schedule()
        schedule["slots"][0]["candidate_seed"] += 1
        with self.assertRaisesRegex(ValueError, "frozen request"):
            worker.run_one_rank(self.request, schedule, self.root / "bad", "2099-01-01T00:00:00Z")
        Path(self.request["human_paths"]["engine"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Engine artifact"):
            self.schedule()

    def test_budget_boundary_preserves_every_slot_without_starting_games(self):
        with patch.object(worker, "run_schedule", side_effect=AssertionError("Started games after deadline")):
            result = self.invoke(deadline="2000-01-01T00:00:00Z")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["scores"]["arms"]["history16-6k"]["counts"],
                         {"N": 4, "W": 0, "L": 0, "D": 0, "U": 4, "missing": 4})
        self.assertEqual(len(result["missing_slots"]), 4)
        self.assertFalse(result["descriptive_parity"]["interval95_inside_band"])
        self.assertTrue((self.root / "result/schedule.json").is_file())
        with self.assertRaises(FileExistsError):
            self.invoke()

    def test_actual_records_native_authorization_replay_and_all_game_scores(self):
        result = self.synthetic()
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["scheduled_games"], result["records_replayed"]), (4, 4))
        self.assertEqual(result["missing_slots"], [])
        self.assertEqual(result["unverified_slots"], [])
        self.assertEqual(result["scores"]["arms"]["history16-6k"]["counts"]["N"], 4)
        self.assertTrue(all(sgf["replayed"] for sgf in result["sgfs"]))
        self.assertEqual(result["scores"]["uncertainty_unit"], "independent_color_pair_block_within_profile")
        self.assertEqual(result["scores"]["resamples"], 10000)
        self.assertFalse(result["human_rank_claim"])
        self.assertFalse(result["qualification_claim"])
        self.assertEqual(file_hash(self.root / "result/scores.json"), result["scores_sha256"])

    def test_runner_crash_retains_partial_records_and_unfilled_slots(self):
        original, calls = matches.run_game, []
        def partial(*args, **kwargs):
            if calls:
                raise RuntimeError("synthetic interruption")
            calls.append(True)
            return original(*args, **kwargs)
        with patch.object(matches, "run_game", partial):
            result = self.synthetic()
        self.assertEqual(result["status"], "failed")
        counts = result["scores"]["arms"]["history16-6k"]["counts"]
        self.assertEqual(counts["N"], 4)
        self.assertGreater(counts["missing"], 0)
        self.assertGreater(result["records_replayed"], 0)
        self.assertTrue(any(e["message"] == "synthetic interruption" for e in result["errors"]))

    def test_replay_failure_does_not_turn_unverified_wins_into_measurements(self):
        with patch.object(worker, "read_records", side_effect=ValueError("bad native replay")):
            result = self.synthetic()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["recorded_games"], 4)
        self.assertEqual(result["records_replayed"], 0)
        self.assertEqual(len(result["unverified_slots"]), 4)
        self.assertEqual(result["scores"]["arms"]["history16-6k"]["counts"]["U"], 4)

    def test_cli_retains_failure_summary_with_all_scheduled_slots(self):
        request_file, schedule_file = self.root / "request.json", self.root / "schedule.json"
        request_pin = save_json(request_file, self.request)
        schedule_pin = save_json(schedule_file, self.schedule())
        result = subprocess.run([sys.executable, "-m", "kenggo.human_rank_matches", str(request_file),
            str(schedule_file), str(self.root / "cli"), "--request-sha256", request_pin,
            "--schedule-sha256", schedule_pin, "--deadline-utc", "2000-01-01T00:00:00Z"],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1, result.stderr)
        summary = json.loads((self.root / "cli/summary.json").read_text())
        self.assertEqual(summary["scores"]["arms"]["history16-6k"]["counts"]["U"], 4)
        self.assertIn('"scheduled_games": 4', result.stdout)


if __name__ == "__main__":
    unittest.main()
