"""Target-rank-only allowance, selection and actual spawn/CLI coverage."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from kenggo import own_rank_study as study, history_study
from kenggo.checkpoints import save_json
from kenggo.continuation_data import read, reference
from kenggo.progressive_training import StopStudy
from kenggo.resource_ledger import BudgetLedger
from kenggo.tracking import capture_provenance
import test_policy_study as fixtures
import test_human_rank_matches as match_fixtures


def probe(cost=600):
    return {rank: {"status": "completed", "scheduled_games": 2, "records_replayed": 2,
                   "costs": {"wall_seconds": cost, "cpu_seconds": cost},
                   "scores": "Not used by sample sizing"} for rank in study.RANKS}


class OwnRankStudyTests(unittest.TestCase):
    def test_sample_count_is_frozen_from_costs_and_never_scores(self):
        first = study.choose_sample(probe(), remaining_wall=100000, remaining_cpu=500000)
        self.assertEqual((first["pairs_per_rank"], first["games"]), (100, 1000))
        changed = probe()
        for rank in changed:
            changed[rank]["scores"] = {"win_rate": 1, "interval": [1, 1]}
        self.assertEqual(first, study.choose_sample(changed, remaining_wall=100000, remaining_cpu=500000))
        second = study.choose_sample(probe(), remaining_wall=50000, remaining_cpu=250000)
        self.assertEqual((second["pairs_per_rank"], second["games"]), (50, 500))
        self.assertEqual(set(second["budgets"]), set(study.RANKS))
        with self.assertRaises(StopStudy):
            study.choose_sample(probe(), remaining_wall=10000, remaining_cpu=100000)

    def test_probe_must_complete_each_rank_and_have_finite_positive_costs(self):
        for field, value in (("status", "failed"), ("records_replayed", 1), ("scheduled_games", 4)):
            changed = probe()
            changed["6k"][field] = value
            with self.subTest(field=field), self.assertRaises(StopStudy):
                study.choose_sample(changed, remaining_wall=1e6, remaining_cpu=1e6)
        changed = probe()
        changed["6k"]["costs"]["cpu_seconds"] = float("nan")
        with self.assertRaises(ValueError):
            study.choose_sample(changed, remaining_wall=1e6, remaining_cpu=1e6)

    def test_changed_plan_cannot_reset_output_allowance_or_count_rule(self):
        original = json.loads(Path("configs/e2_own_rank_v1.json").read_text())
        for key, value in (("output", "runs/retry"), ("sample_choices", [200, 100]),
                           ("max_intervals", 48), ("ranks", ["1k"]), ("cost_factor", 1.0)):
            plan = deepcopy(original)
            plan["parameters"][key] = value
            with patch.object(study, "reference", side_effect=AssertionError("Read data before rejecting plan")):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    study.validate_plan(plan)
        self.assertEqual(history_study.TRIALS, tuple({"id": f"history-{h}", "history": h} for h in (0,8,32,64)))

    def test_launch_reuses_precharged_ledger_and_cannot_restart(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "study"
            output.mkdir()
            ledger = BudgetLedger.create(output / "resources.json", budget_id=study.BUDGET_ID,
                                           gpu_seconds=study.LIMITS["gpu_seconds"])
            ledger.reserve("setup", estimate_gpu_seconds=0, shutdown_gpu_seconds=0, metadata={})
            ledger.record("setup", allocations=[], outcome="completed", arm_shares={"shared": 1},
                          cpu_seconds=123, wall_seconds=12)
            launch = datetime.now(timezone.utc)-timedelta(seconds=60)
            allowance = {"launch_utc": launch.isoformat(),
                "deadline_utc": (launch+timedelta(days=3)).isoformat(),
                "monotonic_launch": time.monotonic()-60,
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
            plan = json.loads(Path("configs/e2_own_rank_v1.json").read_text())
            source = {"commit": "a"*40, "patch_sha256": sha256(b"").hexdigest()}
            with patch.object(study, "OUTPUT", str(output)), patch.object(study, "validate_plan", return_value=allowance), \
                 patch.object(study, "_source_identity", return_value=source):
                active = study.OwnRankStudy(plan, {}, output)
                self.assertEqual(active.deadline.isoformat(), allowance["deadline_utc"])
                self.assertGreaterEqual(active.costs()["elapsed_seconds"], 60)
                self.assertEqual(active.ledger.snapshot()["state"]["entries"][0]["cpu_seconds"], 123)
                with self.assertRaises(FileExistsError):
                    study.OwnRankStudy(plan, {}, output)
                active.finish("completed", "Synthetic controller; no production")
            self.assertFalse(ledger.snapshot()["state"]["reservations"])

    def fake_training(self, root, *, fail=None):
        with patch.object(fixtures, "policy", history_study):
            fake = fixtures.FakeStudy(root, rounds=2, fail=fail)
            parent = Path(root) / "parent.json"
            save_json(parent, {"step": 125000})
            fake.state["parent_checkpoint"] = {**reference(parent), "config": {}, "provenance": {}}
            fake.state["trials"] = [{"id": "target-rank-16", "parameters": {"history": 16},
                                      "training": [], "status": "pending"}]
            fake.plan["parameters"]["model"] = {"blocks": 8, "channels": 128, "rank_conditioned": True,
                                                  "history_input": 64, "history": 16, "target_rank_only": True}
            fake.started = time.monotonic()
            fake.training_end = datetime.now(timezone.utc)+timedelta(hours=24)
            examples = Path(root) / "fitting.json"
            save_json(examples, {"counts": {"train": {"examples": 3999997}}})
            with patch.object(study, "dataset_inputs", return_value={"examples": reference(examples)}):
                study.train(fake, {"history_training": {}, "train_monitor": {}, "epoch_validation": {}})
            return fake

    def test_one_target_rank_arm_seals_committed_selection_before_assessment(self):
        with tempfile.TemporaryDirectory() as root:
            fake = self.fake_training(root)
            self.assertEqual([name for name, _ in fake.calls], [f"target-rank-16-epoch{i:02d}" for i in range(3)])
            trial = fake.state["trials"][0]
            self.assertEqual(trial["selected"]["step"], 125000+2*7813)
            self.assertEqual(trial["selected_new_updates"], 2*7813)
            self.assertEqual(trial["stop_reason"], "validation_plateau")
            selected = json.loads((Path(root)/"selection.json").read_text())
            self.assertIs(selected["assessment_seen"], False)
            self.assertIs(selected["games_seen"], False)
            self.assertIs(selected["assessment_games_admitted"], True)
            for _, config in fake.calls:
                self.assertEqual(config["parameters"]["stage_id"], study.STAGE_ID)
                self.assertEqual(config["parameters"]["model"]["history"], 16)
            with self.assertRaisesRegex(ValueError, "checkpoint, sample or trial"):
                history_study.select_committed(trial, {}, 125000)

    def test_initial_or_tied_initial_selection_blocks_assessment_and_games(self):
        original = fixtures.FakeStudy.stage
        for scores in ((1.0, 1.1, 1.2), (1.0, 1.0, 1.0)):
            def measured_stage(fake, name, config, **options):
                stage, summary = original(fake, name, config, **options)
                commit_ref = summary["commits"][0]
                commit = read(commit_ref)
                metrics = read(commit["metrics"])
                metrics["validation"]["nll"] = scores[config["parameters"]["target_round"]]
                save_json(Path(commit["metrics"]["path"]), metrics, replace=True)
                commit["metrics"] = reference(commit["metrics"]["path"])
                save_json(Path(commit_ref["path"]), commit, replace=True)
                summary["commits"] = [reference(commit_ref["path"])]
                save_json(Path(stage["summary"]["path"]), summary, replace=True)
                stage["summary"] = reference(stage["summary"]["path"])
                return stage, summary

            with self.subTest(scores=scores), tempfile.TemporaryDirectory() as root, \
                 patch.object(fixtures.FakeStudy, "stage", measured_stage):
                with self.assertRaisesRegex(StopStudy, "Initial checkpoint selected"):
                    self.fake_training(root)
                selected = json.loads((Path(root)/"selection.json").read_text())
                self.assertEqual(selected["trial"]["selected"]["step"], 125000)
                self.assertEqual(selected["trial"]["selected_new_updates"], 0)
                self.assertEqual(selected["trial"]["completed_rounds"], 2)
                self.assertEqual(selected["trial"]["best_validation_nll"], 1.0)
                self.assertIs(selected["assessment_games_admitted"], False)
                self.assertIs(selected["assessment_seen"], False)
                self.assertIs(selected["games_seen"], False)

    def test_training_failure_propagates_without_a_retry_or_game_selection(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, "Fixture interval failed"):
                self.fake_training(root, fail="target-rank-16-epoch01")
            self.assertFalse((Path(root)/"selection.json").exists())

    def test_actual_batch_cli_spawns_all_five_ranks_and_retains_rejected_slots(self):
        fixture = match_fixtures.HumanRankMatchesTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        artifact = fixture.request["learned_artifacts"]
        artifact["model_config"]["target_rank_only"] = True
        saved_config = json.loads(Path(artifact["config_path"]).read_text())
        saved_config["parameters"]["model"] = artifact["model_config"]
        fixture.fixture.save_ref("conditioned_config", saved_config)
        artifact["config_sha256"] = fixture.fixture.refs["conditioned_config"]["sha256"]
        fixture.fixture.save_ref("conditioned_checkpoint", {
            "config_sha256": artifact["config_sha256"],
            "provenance_sha256": artifact["provenance_sha256"]})
        artifact["checkpoint_sha256"] = fixture.fixture.refs["conditioned_checkpoint"]["sha256"]
        requests = []
        for index, rank in enumerate(study.RANKS):
            request = deepcopy(fixture.request)
            request.update(rank=rank, pairs=1, seed=30+index, source_revision="0"*40)
            request["learned_artifacts"]["model_config"]["target_rank_only"] = True
            requests.append(request)
        requests_path = fixture.root/"requests.json"
        save_json(requests_path, requests)
        refs = {"requests": reference(requests_path),
                **{key: fixture.fixture.refs[key] for key in ("data", "split", "rules")}}
        config = {"version": "experiment_config_v1", "entity": "fixture", "project": "fixture",
            "base_url": "https://api.wandb.ai", "comparison": "fixture", "arm": "target-rank-16",
            "purpose": "human-rank-batch", "seed": 1, "budget_id": "fixture", "inputs": refs,
            "parameters": {"deadline_utc": (datetime.now(timezone.utc)+timedelta(minutes=10)).isoformat()}}
        provenance, _ = capture_provenance(Path.cwd(), refs)
        config_path, provenance_path = fixture.root/"batch-config.json", fixture.root/"batch-provenance.json"
        cp, pp = save_json(config_path, config), save_json(provenance_path, provenance)
        output = fixture.root/"batch"
        output.mkdir()
        result = subprocess.run([sys.executable, "-m", "kenggo.own_rank_jobs", str(config_path),
            str(provenance_path), str(output), "--config-sha256", cp, "--provenance-sha256", pp],
            capture_output=True, text=True, timeout=120,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
        summary = json.loads((output/"summary.json").read_text())
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["scheduled_games"], 10)
        self.assertEqual(summary["unreported_ranks"], [])
        self.assertEqual(set(summary["ranks"]), set(study.RANKS))
        for rank, ref in summary["ranks"].items():
            saved = json.loads(Path(ref["path"]).read_text())
            self.assertIn("no opponent-rank input", saved["scope"])
            self.assertEqual(saved["scores"]["arms"][f"history16-{rank}"]["counts"]["U"], 2)
            self.assertIn("clean, committed source", saved["errors"][0]["message"])
            self.assertFalse((output/rank/"matches").exists())


if __name__ == "__main__":
    unittest.main()
