from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import unittest
from unittest.mock import patch

from kenggo import calibration_matches
from kenggo.calibration_analysis import read_pair
from kenggo.calibration_study import budget_allows_wave, make_plan, pair_seed, player_seeds, profile_signature
from kenggo.continuation_data import reference
from kenggo.learner import ModelConfig
import test_baseline_matches as fixtures
import test_human_rank_matches as rank_fixtures


class StudyChecks(unittest.TestCase):
    def test_balanced_waves_have_shared_seeds_then_independent_holdout(self):
        cfg = {"seed": 789, "imitation_seed": 44, "ranks": ["12k", "1k"], "arm_order": ["raw", "six", "greedy"]}
        pools = {}
        for stage in ("screen", "confirmation"):
            row = {}
            for rank in cfg["ranks"]:
                seed = pair_seed(cfg["seed"], stage, rank, 1)
                row[rank] = {"seed": seed, "player_seeds": player_seeds(seed)}
            pools[stage] = [row]
        screen = make_plan(cfg, pools, "screen", 1)
        hold = make_plan(cfg, pools, "confirmation", 1, {"12k": "raw", "1k": "six"})
        self.assertEqual(len(screen["jobs"]), 6)
        self.assertEqual(len(hold["jobs"]), 2)
        for r in cfg["ranks"]:
            common = {tuple(x["player_seeds"]) for x in screen["jobs"] if x["rank"] == r}
            self.assertEqual(len(common), 1)
            self.assertNotIn(next(tuple(x["player_seeds"]) for x in hold["jobs"] if x["rank"] == r), common)
        self.assertEqual(screen, make_plan(cfg, pools, "screen", 1))
        self.assertFalse(budget_allows_wave([100, 120, 90], 144+5, 1.2, 5))
        self.assertTrue(budget_allows_wave([500, 100, 120, 90], 150, 1.2, 5))

    def test_incremental_slot_recovery_checks_source_and_both_player_seeds(self):
        f = rank_fixtures.HumanRankMatchesTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.bind_model(ModelConfig(1, 16, True, 64, 16, target_rank_only=True))
        def native(engine, record):
            if record["slot"]["candidate_color"] == "W":
                raise ValueError("second replay unavailable")
            return {"snapshot": record["snapshot"], "actions": record["actual_actions"], "native_call": {"kind": "native"}}
        out = f.root / "pair"
        with (patch.object(calibration_matches, "_source_identity", return_value=f.source),
              patch("kenggo.matches._Worker", fixtures.InlineWorker),
              patch("kenggo.matches._resolve_factory", return_value=fixtures.synthetic_factory),
              patch("kenggo.baseline_matches.RefereeFactory.__call__", lambda fac: fixtures.SyntheticReferee(fac.profile_sha256)),
              patch.object(calibration_matches, "_native_prefix", side_effect=native)):
            calibration_matches.play_pair(f.request, "8k", "raw", None, 345, f.source, out,
                                          datetime.now(timezone.utc) + timedelta(hours=1))
        schedule = json.loads((out / "schedule.json").read_text())
        spec = {"arm": "raw", "rank": "8k", "seed": 345, "player_seeds": player_seeds(345)}
        entry = {"status": "failed", "result": None, "partial": None,
                 "slots": [reference(out / "slots/s00000000.json")]}
        args = [entry, spec, {"source": f.source}, {"arms": {"raw": None}}, profile_signature(schedule)]
        rows, good = read_pair(*args)
        self.assertFalse(good)
        self.assertEqual([(r["color"], r["verified"]) for r in rows], [("B", True)])
        entry["partial"] = reference(out / "partial-result.json")
        rows, good = read_pair(*args)
        self.assertFalse(good)
        self.assertEqual([r["verified"] for r in rows], [True, False])
        bad = deepcopy(args)
        bad[1]["player_seeds"].reverse()
        with self.assertRaisesRegex(ValueError, "player seeds"):
            read_pair(*bad)
