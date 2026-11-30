"""Synthetic CPU coverage of history migration, policy-only updates and exact resume."""

import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

from kenggo import continuation_training as worker, history_recipe, learned_agent, policy_recipe
from kenggo.checkpoints import file_hash, json_hash, read_json, restore_rng, rng_state, save_checkpoint, save_json
from kenggo.encoding import INPUT_KEYS, apply_normalizer, encode
from kenggo.go import Game, PASS
from kenggo.learner import ModelConfig, PopulationModel
from kenggo.supervised import TrainingData, train_step
import test_continuation_training as continuation_fixture
import test_policy_training as policy_fixture
from test_history_model import history_inputs
from test_continuation_data import fixture as lineage_fixture, refs as lineage_refs
import test_history_data as data_fixture


class HistoryInferenceTests(policy_fixture.CPUChecks):
    def test_history_checkpoint_keeps_training_normalizer_and_encodes_live_history(self):
        self.addCleanup(restore_rng, rng_state())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fitted, current, _ = lineage_fixture(root)
            inputs = lineage_refs(current, fitted)
            profile = root / "profile.json"
            inputs["profile"] = {"path": str(profile), "sha256": save_json(profile, {"fixture_only": True})}
            model_config = ModelConfig(blocks=1, channels=16, history_input=64, history=16)
            config = {"version": "experiment_config_v1", "inputs": inputs,
                "parameters": {"recipe": history_recipe.RECIPE, "model": model_config.to_dict(),
                    "inference_contract": "komi_comparison_v1", "training_komi_halfpoints": [1, 13]}}
            config_path = root / "config.json"
            config_pin = save_json(config_path, config)
            provenance_pin = json_hash({"fixture_only": True})
            model = PopulationModel(model_config).eval()
            with torch.no_grad():
                model.history_stem.weight.normal_(0, 0.03)
                model.history_metadata.weight.normal_(0, 0.03)
            optimizer = worker._policy_optimizer(model, history_recipe.DEFAULTS)
            checkpoint = save_checkpoint(root / "checkpoints", model, optimizer, step=0, progress={},
                config_sha256=config_pin, provenance_sha256=provenance_pin)
            artifacts = learned_agent.LearnedArtifacts(checkpoint["path"], checkpoint["sha256"],
                str(config_path), config_pin, provenance_pin, str(fitted.normalizer_path),
                fitted.normalizer_sha256, current.examples_sha256, model_config)
            random = rng_state()
            policy = learned_agent.LearnedPolicy.load(artifacts)
            self.addCleanup(policy.close)
            self.assert_exact(rng_state(), random)
            self.assertEqual(policy._normalizer["examples_sha256"], fitted.examples_sha256)
            self.assertEqual(policy.inference_komi_halfpoints, (1, 13))
            game = Game.new().play("B", 0).play("W", PASS)
            row = apply_normalizer(encode(game, history=64), policy._normalizer)
            tensors = {name: torch.from_numpy(row[name][None]) for name in INPUT_KEYS}
            with torch.no_grad():
                expected = model(tensors)
            logits, value = policy.predict(game)
            self.assert_exact(logits, expected[0][0])
            self.assertEqual(value, float(expected[1][0]))
            profile = learned_agent.learned_agent_profile("history-fixture", artifacts, None,
                                                        source_revision="a" * 40, panel="candidate").data
            self.assertEqual(profile["history"], 16)
            self.assertEqual(profile["model"], model_config.to_dict())


class HistoryIntegrationTests(policy_fixture.CPUChecks):
    def test_real_sidecars_training_migration_and_shared_assessment_work_together(self):
        self.addCleanup(restore_rng, rng_state())
        fixture = data_fixture.HistoryDataTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        prepared, root = fixture.prepare(), fixture.root
        refs = {**fixture.inputs, "data": fixture.preparation_ref, "rules": fixture.preparation_ref}
        parent_config = {"version": "experiment_config_v1", "entity": "fixture", "project": "fixture",
            "base_url": "https://api.wandb.ai", "comparison": "history-fixture", "arm": "parent",
            "purpose": "continuation-training", "budget_id": "synthetic", "seed": 20261129,
            "inputs": refs, "parameters": {"recipe": policy_recipe.RECIPE, **policy_recipe.DEFAULTS,
                "model": ModelConfig(blocks=1, channels=16).to_dict()}}
        parent_config_path, parent_provenance_path = root / "parent-config.json", root / "parent-provenance.json"
        config_pin = save_json(parent_config_path, parent_config)
        provenance = {"version": "experiment_provenance_v1", "source": continuation_fixture.SOURCE,
                      "inputs": refs, "environment": {"fixture_only": True}}
        provenance_pin = save_json(parent_provenance_path, provenance)
        model = PopulationModel(ModelConfig(blocks=1, channels=16))
        optimizer = worker._policy_optimizer(model, policy_recipe.DEFAULTS)
        parent = save_checkpoint(root / "parent-checkpoint", model, optimizer, step=0,
            progress={"completed_updates": 0, "presented_examples": 0},
            config_sha256=config_pin, provenance_sha256=provenance_pin)
        config = {**parent_config, "arm": "history-16", "inputs": {**refs,
            "parent_checkpoint": parent, "parent_config": continuation_fixture.reference(parent_config_path),
            "parent_provenance": continuation_fixture.reference(parent_provenance_path),
            **{name: prepared[name] for name in ("train_monitor", "epoch_validation", "history_training")}},
            "parameters": {"recipe": history_recipe.RECIPE, **history_recipe.DEFAULTS,
                "stage_id": "history-integration", "round_updates": 2, "training_rows": 8,
                "model": ModelConfig(blocks=1, channels=16, history_input=64, history=16).to_dict(),
                "device": "cpu", "batch_size": 4, "recovery_updates": 2, "eval_batch_size": 2,
                "checkpoint_reserve_seconds": 5,
                "deadline_utc": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()}}
        config_path, provenance_path = root / "config.json", root / "provenance.json"
        config_pin = save_json(config_path, config)
        provenance_pin = save_json(provenance_path, {**provenance, "inputs": config["inputs"],
                                                   "source": worker._source_identity()})
        output = root / "worker"
        output.mkdir()
        result = subprocess.run([sys.executable, "-m", "kenggo.continuation_training",
            str(config_path), str(provenance_path), str(output), "--config-sha256", config_pin,
            "--provenance-sha256", provenance_pin, "--fixture-only"],
            capture_output=True, text=True, timeout=60,
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = read_json(output / "training_summary.json", file_hash(output / "training_summary.json"))
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["completed_updates"], 2)
        self.assertEqual(len(summary["commits"]), 2)
        latest = summary["latest_checkpoint"]
        params, model_config = worker._parameters(config, fixture_only=True)
        resume_config = {**config, "inputs": {**config["inputs"],
            "parent_checkpoint": {key: latest[key] for key in ("path", "sha256")},
            "parent_config": latest["config"], "parent_provenance": latest["provenance"]}}
        continued, _, _, _ = worker._load_parent(resume_config, params, model_config, "cpu")
        assessment = worker.evaluate_diagnostic(continued, prepared["assessments"]["validation_development_komi13"],
            normalizer_sha256=refs["normalizer"]["sha256"], purpose="assessment", fixture_only=True)
        parent_assessment = worker.evaluate_diagnostic(model, prepared["assessments"]["validation_development_komi13"],
            normalizer_sha256=refs["normalizer"]["sha256"], purpose="assessment", fixture_only=True)
        self.assertEqual(assessment["diagnostic_sha256"], parent_assessment["diagnostic_sha256"])
        self.assertEqual(assessment["evaluated_rows"], 4)
        self.assertEqual(assessment["policy_count"], parent_assessment["policy_count"])


class HistoryTrainingTests(policy_fixture.CPUChecks):
    def setUp(self):
        self.fixture = continuation_fixture.ContinuationTrainingTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.root
        self.fixture.config["arm"] = "lr-3e-4"
        self.fixture.config["parameters"].update(policy_recipe.DEFAULTS,
            recipe=policy_recipe.RECIPE, stage_id="policy-fixture")
        self.parent = self.fixture.execute("policy-parent")["latest_checkpoint"]
        self.base_data = self.fixture.data
        inputs = self.with_history(self.base_data.inputs)
        self.data = TrainingData(inputs, self.base_data.labels, self.base_data.row_keys,
            self.base_data.examples_sha256, self.base_data.normalizer_sha256, self.base_data.split_sha256)
        self.diagnostics = {}
        for purpose, ref in (("train_monitor", self.fixture.monitor), ("epoch_validation", self.fixture.validation)):
            diagnostic = worker.load_diagnostic(ref, purpose, self.data.normalizer_sha256, fixture_only=True)
            self.diagnostics[purpose] = replace(diagnostic, inputs=self.with_history(diagnostic.inputs))
        history_path = self.root / "history-training.json"
        history_pin = save_json(history_path, {"fixture_only": True, "examples": self.data.examples_sha256,
                                               "row_keys": list(self.data.row_keys)})
        self.fixture.config = self.fixture.continued(self.parent,
            recipe=history_recipe.RECIPE, stage_id="history-fixture", **history_recipe.DEFAULTS)
        self.fixture.config.update(seed=20261129, arm="history-8")
        self.fixture.config["parameters"]["model"] = ModelConfig(
            blocks=1, channels=16, history_input=64, history=8).to_dict()
        self.fixture.config["inputs"]["history_training"] = {"path": str(history_path), "sha256": history_pin}
        training = mock.patch("kenggo.history_data.load_training", return_value=self.data)
        diagnostic = mock.patch("kenggo.history_data.load_diagnostic", side_effect=lambda ref, purpose, *args, **kwargs:
                                self.diagnostics[purpose])
        training.start()
        diagnostic.start()
        self.addCleanup(training.stop)
        self.addCleanup(diagnostic.stop)

    @staticmethod
    def with_history(inputs):
        tensors = {name: torch.from_numpy(value.copy()) for name, value in inputs.items()}
        return {name: value.numpy() for name, value in history_inputs(tensors, length=16).items()}

    def payload(self, checkpoint):
        manifest = read_json(checkpoint["path"], checkpoint["sha256"])
        return torch.load(Path(checkpoint["path"]).parent / manifest["file"], map_location="cpu", weights_only=True)

    def initial(self, name="initial", *, history=8):
        config = copy.deepcopy(self.fixture.config)
        config["arm"] = f"history-{history}"
        config["parameters"].update(evaluate_only=True, target_round=0)
        config["parameters"]["model"]["history"] = history
        return self.fixture.execute(name, config)

    def test_every_arm_migrates_identical_predictions_rng_and_an_empty_policy_optimizer(self):
        parent = self.payload(self.parent)
        self.assertTrue(parent["optimizer"]["state"])
        old_model = PopulationModel(ModelConfig(blocks=1, channels=16))
        old_model.load_state_dict(parent["model"])
        batch, _ = self.base_data.batch(0, 4, 20261129, full_batch=True)
        expected = old_model(batch)
        for history in (0, 8, 16, 32, 64):
            with self.subTest(history=history):
                result = self.initial("initial-" + str(history), history=history)
                saved = self.payload(result["latest_checkpoint"])
                self.assertEqual(saved["optimizer"]["state"], {})
                group = saved["optimizer"]["param_groups"][0]
                self.assertEqual(group["lr"], 0.0003)
                self.assertEqual(group["weight_decay"], 0)
                self.assertFalse(any(name.startswith("value.") for name in group["param_names"]))
                self.assert_exact(saved["rng"], parent["rng"])
                self.assert_exact({name: saved["model"][name] for name in parent["model"]}, parent["model"])
                added = set(saved["model"]) - set(parent["model"])
                self.assertTrue(all(torch.count_nonzero(saved["model"][name]) == 0 for name in added))
                model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=history))
                model.load_state_dict(saved["model"])
                with torch.no_grad():
                    actual = model(history_inputs(batch, length=16))
                self.assert_exact(actual, expected)
                migration = result["progress"]["history_initialization"]
                self.assertEqual(migration["parent_checkpoint"]["sha256"], self.parent["sha256"])
                self.assertEqual(migration["parent_checkpoint"]["config"], self.parent["config"])
                self.assertEqual(migration["parent_checkpoint"]["provenance"], self.parent["provenance"])
                self.assertEqual(set(migration["zero_initialized_parameters"]), added)
                self.assertEqual(result["progress"]["sampler_step"], 0)
                self.assertEqual(result["progress"]["lifetime_updates"], parent["step"])
                self.assertEqual(result["history_parameter_count"], sum(saved["model"][name].numel() for name in added))
                self.assertEqual(result["model_parameter_count"], sum(value.numel() for value in saved["model"].values()))

    def test_zero_history_control_matches_the_existing_policy_update_path_exactly(self):
        control = copy.deepcopy(self.fixture.config)
        control["arm"] = "history-0"
        control["parameters"]["model"]["history"] = 0
        legacy = copy.deepcopy(control)
        legacy["arm"] = "legacy-control"
        legacy["parameters"].update(recipe=policy_recipe.RECIPE, stage_id="legacy-control",
                                     model=ModelConfig(blocks=1, channels=16).to_dict())
        legacy["inputs"].pop("history_training")
        before = self.fixture.execute("legacy", legacy)
        after = self.fixture.execute("control", control)
        expected, actual = self.payload(before["latest_checkpoint"]), self.payload(after["latest_checkpoint"])
        for key in ("model", "optimizer", "rng", "module_training"):
            self.assert_exact(actual[key], expected[key])
        for key in ("sampler_step", "lifetime_updates", "lifetime_examples", "epoch_metrics", "stopping", "policy_schedule"):
            self.assertEqual(after["progress"][key], before["progress"][key])

    def test_partial_history_round_resumes_exact_optimizer_rng_and_policy_only_updates(self):
        initial = self.initial()
        config = self.fixture.continued(initial["latest_checkpoint"])
        uninterrupted = self.fixture.execute("uninterrupted", config)
        updates = []

        def step(*args, **options):
            self.assertEqual(options["value_weight"], 0)
            metrics = train_step(*args, **options)
            updates.append(metrics)
            return metrics

        def stop(_):
            if len(updates) == 2:
                raise worker.BudgetStop("synthetic history interruption")

        with mock.patch.object(worker, "train_step", side_effect=step), \
                mock.patch.object(worker._Budget, "check", stop):
            partial = self.fixture.execute("partial", config)
        self.assertEqual(partial["status"], "partial")
        self.assertEqual(partial["progress"]["partial_round"]["updates"], 2)
        resumed = self.fixture.execute("resumed", self.fixture.continued(partial["latest_checkpoint"]))
        self.assertEqual(resumed["completed_updates"], 2)
        expected, actual = self.payload(uninterrupted["latest_checkpoint"]), self.payload(resumed["latest_checkpoint"])
        for key in ("model", "optimizer", "rng", "module_training"):
            self.assert_exact(actual[key], expected[key])
        for key in ("sampler_step", "lifetime_updates", "lifetime_examples", "epoch_metrics", "policy_schedule",
                    "stopping", "history_initialization"):
            self.assertEqual(resumed["progress"][key], uninterrupted["progress"][key])
        parent = self.payload(self.parent)
        for name, value in parent["model"].items():
            if name.startswith("value."):
                self.assert_exact(actual["model"][name], value)

    def test_resume_rejects_different_window_sidecar_stage_or_arm_before_any_update(self):
        initial = self.initial()
        changed_path = self.root / "changed-history.json"
        save_json(changed_path, {"fixture_only": True, "different": True})
        mutations = {
            "window": lambda c: c["parameters"]["model"].update(history=32),
            "sidecar": lambda c: c["inputs"].update(history_training={"path": str(changed_path), "sha256": file_hash(changed_path)}),
            "stage": lambda c: c["parameters"].update(stage_id="different"),
            "arm": lambda c: c.update(arm="history-32"),
        }
        for name, mutate in mutations.items():
            config = self.fixture.continued(initial["latest_checkpoint"])
            mutate(config)
            with self.subTest(name=name), mock.patch.object(worker, "train_step") as update:
                with self.assertRaises(ValueError):
                    self.fixture.execute("reject-" + name, config)
                update.assert_not_called()

    def test_parent_assessment_uses_the_same_sample_without_inventing_history(self):
        parent = self.payload(self.parent)
        old_model = PopulationModel(ModelConfig(blocks=1, channels=16))
        old_model.load_state_dict(parent["model"])
        extended = self.diagnostics["epoch_validation"]
        original = worker.load_diagnostic(self.fixture.validation, "epoch_validation",
                                          self.data.normalizer_sha256, fixture_only=True)
        before = copy.deepcopy(old_model.state_dict())
        random = rng_state()
        first = worker.evaluate_epoch(old_model, original, include_predictions=True)
        second = worker.evaluate_epoch(old_model, extended, include_predictions=True)
        self.assertEqual(first, second)
        self.assert_exact(old_model.state_dict(), before)
        self.assert_exact(rng_state(), random)
        model = PopulationModel(ModelConfig(blocks=1, channels=16, history_input=64, history=8))
        with self.assertRaisesRegex(ValueError, "invent"):
            worker.evaluate_epoch(model, original)

    def test_history_recipe_does_not_allow_loss_schedule_or_window_drift(self):
        for change in ({"value_loss_weight": 1}, {"learning_rate": 0.001}, {"weight_decay": 0.0001},
                       {"lr_factor": 0.5}, {"min_rounds": 7}, {"patience": True}):
            config = copy.deepcopy(self.fixture.config)
            config["parameters"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker._parameters(config, fixture_only=True)
        for recipe, model in ((history_recipe.RECIPE, ModelConfig(blocks=1, channels=16)),
                              (policy_recipe.RECIPE, ModelConfig(blocks=1, channels=16, history_input=64, history=8))):
            config = copy.deepcopy(self.fixture.config)
            config["parameters"].update(recipe=recipe, model=model.to_dict())
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                worker._parameters(config, fixture_only=True)


if __name__ == "__main__":
    unittest.main()
