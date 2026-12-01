"""Target-rank isolation through training, diagnostics, checkpoints and live play."""

import copy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

import torch

from kenggo import continuation_training as worker, history_recipe, learned_agent, policy_recipe
from kenggo.checkpoints import (file_hash, json_hash, read_json, restore_rng, rng_state,
                                save_checkpoint, save_json, seed_all)
from kenggo.encoding import Context, apply_normalizer, encode
from kenggo.go import Game
from kenggo.kgs_source import RANKS
from kenggo.learner import ModelConfig, PopulationModel, model_inputs
from kenggo.supervised import train_step
import test_continuation_data as lineage_fixture
import test_continuation_training as continuation_fixture
import test_history_data as data_fixture
import test_history_model as history_model_fixture
import test_history_training as history_training_fixture
import test_learner as learner_fixture
import test_policy_training as policy_fixture
import test_supervised as supervised_fixture


def target_config():
    return ModelConfig(blocks=1, channels=16, history_input=64, history=16, target_rank_only=True)


def shared_inputs():
    return history_model_fixture.history_inputs(
        learner_fixture.model_inputs(context=Context("5k", "1d")), length=16)


class OwnRankModelTests(policy_fixture.CPUChecks):
    def setUp(self):
        self.addCleanup(restore_rng, rng_state())
        seed_all(20261201)

    def test_model_requires_one_rank_and_adapter_preserves_shared_records(self):
        self.assertEqual(ModelConfig().to_dict(),
                         {"blocks": 8, "channels": 128, "rank_conditioned": True})
        config = target_config()
        self.assertTrue(config.to_dict()["target_rank_only"])
        model = PopulationModel(config)
        self.assertEqual(model.metadata[0].in_features, 49)
        shared = shared_inputs()
        before = copy.deepcopy(shared)
        with self.assertRaises(ValueError):
            model(shared)
        inputs = model_inputs(shared, config)
        self.assertEqual(inputs["ranks"].shape, (2, 1))
        self.assertEqual(inputs["rank_valid"].shape, (2, 1))
        self.assert_exact(inputs["ranks"][:, 0], shared["ranks"][:, 0])
        with torch.no_grad():
            actual = model(inputs)
            repeated = model(model_inputs(inputs, config))
        self.assert_exact(actual, repeated)
        self.assert_exact(shared, before)
        for options in ({"target_rank_only": 1},
                        {"target_rank_only": True, "rank_conditioned": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ModelConfig(**options)

    def test_opponent_payload_is_invisible_but_target_rank_changes_policy_and_receives_gradients(self):
        config = target_config()
        model = PopulationModel(config)
        original = shared_inputs()
        own_id, other_id = RANKS.index("5k") + 1, RANKS.index("1d") + 1
        original["ranks"][:, 0] = own_id
        original["rank_valid"][:, 0] = True
        different_opponent = copy.deepcopy(original)
        different_opponent["ranks"][:, 1] = 32767
        different_opponent["rank_valid"][:, 1] = torch.tensor([False, True])
        different_target = copy.deepcopy(original)
        different_target["ranks"][:, 0] = other_id
        with torch.no_grad():
            expected = model(model_inputs(original, config))
            self.assert_exact(model(model_inputs(different_opponent, config)), expected)
            self.assertFalse(torch.equal(model(model_inputs(different_target, config))[0], expected[0]))
        optimizer = worker._policy_optimizer(model, history_recipe.DEFAULTS)
        train_step(model, optimizer, original, supervised_fixture.labels(), clock_dropout=0, value_weight=0)
        gradient = model.rank_embedding.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(int(torch.count_nonzero(gradient[own_id])), 0)
        self.assertEqual(int(torch.count_nonzero(gradient[other_id])), 0)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_training_updates_cannot_depend_on_opponent_rank_or_its_mask(self):
        first = PopulationModel(target_config())
        second = copy.deepcopy(first)
        inputs = shared_inputs()
        changed = copy.deepcopy(inputs)
        changed["ranks"][:, 1] = -32768
        changed["rank_valid"][:, 1] = ~changed["rank_valid"][:, 1]
        first_optimizer = worker._policy_optimizer(first, history_recipe.DEFAULTS)
        second_optimizer = worker._policy_optimizer(second, history_recipe.DEFAULTS)
        expected = train_step(first, first_optimizer, inputs, supervised_fixture.labels(),
                              clock_dropout=0, value_weight=0)
        actual = train_step(second, second_optimizer, changed, supervised_fixture.labels(),
                            clock_dropout=0, value_weight=0)
        self.assertEqual(actual, expected)
        self.assert_exact(second.state_dict(), first.state_dict())
        self.assert_exact(second_optimizer.state_dict(), first_optimizer.state_dict())


class OwnRankTrainingTests(policy_fixture.CPUChecks):
    def setUp(self):
        self.history = history_training_fixture.HistoryTrainingTests()
        self.addCleanup(self.history.doCleanups)
        self.history.setUp()
        self.fixture = self.history.fixture
        self.fixture.config["arm"] = "own-rank"
        self.fixture.config["parameters"]["model"] = target_config().to_dict()

    def initial(self):
        config = copy.deepcopy(self.fixture.config)
        config["parameters"].update(evaluate_only=True, target_round=0)
        return self.fixture.execute("own-rank-initial", config)

    def test_stopping_predictions_ignore_opponent_inputs_without_changing_sample_or_rng(self):
        model = PopulationModel(target_config())
        diagnostic = self.history.diagnostics["epoch_validation"]
        changed_inputs = {name: value.copy() for name, value in diagnostic.inputs.items()}
        changed_inputs["ranks"][:, 1] = 32767
        changed_inputs["rank_valid"][:, 1] = True
        changed = replace(diagnostic, inputs=changed_inputs)
        random = rng_state()
        expected = worker.evaluate_epoch(model, diagnostic, include_predictions=True)
        actual = worker.evaluate_epoch(model, changed, include_predictions=True)
        self.assertEqual(actual, expected)
        self.assert_exact(rng_state(), random)
        self.assertEqual(diagnostic.inputs["ranks"].shape[1], 2)

    def test_migration_preserves_unknown_opponent_predictions_rng_and_frozen_weights(self):
        parent = self.history.payload(self.history.parent)
        result = self.initial()
        saved = self.history.payload(result["latest_checkpoint"])
        self.assert_exact(saved["rng"], parent["rng"])
        self.assertEqual(saved["optimizer"]["state"], {})
        group = saved["optimizer"]["param_groups"][0]
        self.assertEqual(group["lr"], 0.0003)
        self.assertEqual(group["weight_decay"], 0)
        self.assertFalse(any(name.startswith("value.") for name in group["param_names"]))
        transformed = {"metadata.0.weight", "metadata.0.bias"}
        for name in set(parent["model"]) - transformed:
            self.assert_exact(saved["model"][name], parent["model"][name])
        added = set(saved["model"]) - set(parent["model"])
        self.assertEqual(added, {"history_stem.weight", "history_metadata.weight"})
        self.assertTrue(all(torch.count_nonzero(saved["model"][name]) == 0 for name in added))
        self.assertEqual(saved["model"]["metadata.0.weight"].shape, (16, 49))
        old = PopulationModel(ModelConfig(blocks=1, channels=16))
        old.load_state_dict(parent["model"])
        migrated = PopulationModel(target_config())
        migrated.load_state_dict(saved["model"])
        inputs, _ = self.history.base_data.batch(0, 4, 20261129, full_batch=True)
        inputs["ranks"][:, 0] = RANKS.index("5k") + 1
        inputs["rank_valid"][:, 0] = torch.tensor([True, False, True, False])
        inputs["ranks"][:, 1] = -32768
        inputs["rank_valid"][:, 1] = False
        with torch.no_grad():
            expected = old(inputs)
            actual = migrated(model_inputs(history_model_fixture.history_inputs(inputs, length=16),
                                           migrated.config))
        for observed, reference in zip(actual, expected):
            torch.testing.assert_close(observed, reference, rtol=2e-5, atol=2e-6)
        migration = result["progress"]["history_initialization"]
        self.assertEqual(set(migration["transformed_parameters"]), transformed)
        self.assertEqual(set(migration["copied_parameters"]), set(parent["model"]) - transformed)
        self.assertTrue(migration["prior_training_used_opponent_ranks"])
        self.assertEqual(migration["parent_checkpoint"]["sha256"], self.history.parent["sha256"])
        self.assertEqual(result["progress"]["sampler_step"], 0)
        self.assertEqual(result["progress"]["lifetime_updates"], parent["step"])

    def test_resume_cannot_restore_an_opponent_rank_input_before_an_update(self):
        initial = self.initial()
        config = self.fixture.continued(initial["latest_checkpoint"])
        config["parameters"]["model"]["target_rank_only"] = False
        with mock.patch.object(worker, "train_step") as update:
            with self.assertRaises(ValueError):
                self.fixture.execute("wrong-rank-contract", config)
            update.assert_not_called()


class OwnRankInferenceTests(policy_fixture.CPUChecks):
    def test_loaded_policy_uses_target_rank_for_both_colors_and_ignores_opponent_context(self):
        self.addCleanup(restore_rng, rng_state())
        seed_all(20261201)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fitted, current, _ = lineage_fixture.fixture(root)
            inputs = lineage_fixture.refs(current, fitted)
            profile_path = root / "profile.json"
            inputs["profile"] = {"path": str(profile_path),
                                 "sha256": save_json(profile_path, {"fixture_only": True})}
            model_config = target_config()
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
            checkpoint = save_checkpoint(root / "checkpoint", model, optimizer, step=0, progress={},
                config_sha256=config_pin, provenance_sha256=provenance_pin)
            artifacts = learned_agent.LearnedArtifacts(checkpoint["path"], checkpoint["sha256"],
                str(config_path), config_pin, provenance_pin, str(fitted.normalizer_path),
                fitted.normalizer_sha256, current.examples_sha256, model_config)
            random = rng_state()
            policy = learned_agent.LearnedPolicy.load(artifacts)
            self.addCleanup(policy.close)
            self.assert_exact(rng_state(), random)
            for game in (Game.new(), Game.new().play("B", 0)):
                def context(own, opponent):
                    return Context(own, opponent) if game.position.to_play == "B" else Context(opponent, own)

                expected = policy.predict(game, context("5k", None))
                for opponent in ("12k", "1d"):
                    with self.subTest(mover=game.position.to_play, opponent=opponent):
                        self.assert_exact(policy.predict(game, context("5k", opponent)), expected)
                self.assertFalse(torch.equal(policy.predict(game, context("1d", None))[0], expected[0]))
                raw = encode(game, context("5k", "12k"), history=64)
                normalized = apply_normalizer(raw, policy._normalizer)
                tensors = {name: torch.from_numpy(value[None]) for name, value in normalized.items()}
                with torch.no_grad():
                    direct = model(model_inputs(tensors, model_config))
                actual = policy.predict_batch(tensors, normalizer_sha256=fitted.normalizer_sha256)
                self.assert_exact(actual, direct)
                raw_tensors = {name: torch.from_numpy(value[None]) for name, value in raw.items()}
                self.assert_exact(policy.predict_raw_batch(raw_tensors), direct)
            profile = learned_agent.learned_agent_profile("own-rank-fixture", artifacts, "5k",
                                                        source_revision="a" * 40, panel="candidate").data
            self.assertTrue(profile["model"]["target_rank_only"])
            self.assertEqual(profile["conditioning_rank"], "5k")


class OwnRankCLIIntegrationTests(policy_fixture.CPUChecks):
    def test_actual_cli_trains_resumes_and_assesses_the_single_rank_model(self):
        self.addCleanup(restore_rng, rng_state())
        seed_all(20261201)
        fixture = data_fixture.HistoryDataTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        prepared, root = fixture.prepare(), fixture.root
        refs = {**fixture.inputs, "data": fixture.preparation_ref, "rules": fixture.preparation_ref}
        parent_config = {"version": "experiment_config_v1", "entity": "fixture", "project": "fixture",
            "base_url": "https://api.wandb.ai", "comparison": "own-rank-fixture", "arm": "parent",
            "purpose": "continuation-training", "budget_id": "synthetic", "seed": 20261129,
            "inputs": refs, "parameters": {"recipe": policy_recipe.RECIPE, **policy_recipe.DEFAULTS,
                "model": ModelConfig(blocks=1, channels=16).to_dict()}}
        config_path, provenance_path = root / "parent-config.json", root / "parent-provenance.json"
        config_pin = save_json(config_path, parent_config)
        provenance = {"version": "experiment_provenance_v1", "source": worker._source_identity(),
                      "inputs": refs, "environment": {"fixture_only": True}}
        provenance_pin = save_json(provenance_path, provenance)
        parent_model = PopulationModel(ModelConfig(blocks=1, channels=16))
        optimizer = worker._policy_optimizer(parent_model, policy_recipe.DEFAULTS)
        parent = save_checkpoint(root / "parent-checkpoint", parent_model, optimizer, step=0,
            progress={"completed_updates": 0, "presented_examples": 0},
            config_sha256=config_pin, provenance_sha256=provenance_pin)
        config = {**parent_config, "arm": "own-rank", "inputs": {**refs,
            "parent_checkpoint": parent, "parent_config": continuation_fixture.reference(config_path),
            "parent_provenance": continuation_fixture.reference(provenance_path),
            **{name: prepared[name] for name in ("train_monitor", "epoch_validation", "history_training")}},
            "parameters": {"recipe": history_recipe.RECIPE, **history_recipe.DEFAULTS,
                "stage_id": "own-rank-integration", "round_updates": 2, "training_rows": 8,
                "model": target_config().to_dict(), "device": "cpu", "batch_size": 4,
                "recovery_updates": 2, "eval_batch_size": 2, "checkpoint_reserve_seconds": 5,
                "deadline_utc": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()}}

        def execute(name, request):
            config_path, provenance_path = root / (name + "-config.json"), root / (name + "-provenance.json")
            config_pin = save_json(config_path, request)
            provenance_pin = save_json(provenance_path, {**provenance, "inputs": request["inputs"]})
            output = root / name
            output.mkdir()
            result = subprocess.run([sys.executable, "-m", "kenggo.continuation_training",
                str(config_path), str(provenance_path), str(output), "--config-sha256", config_pin,
                "--provenance-sha256", provenance_pin, "--fixture-only"], capture_output=True, text=True,
                timeout=60, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return read_json(output / "training_summary.json", file_hash(output / "training_summary.json"))

        first = execute("first", config)
        self.assertEqual(first["status"], "completed")
        self.assertEqual(first["completed_updates"], 2)
        checkpoint = first["latest_checkpoint"]
        resume = {**config, "inputs": {**config["inputs"],
            "parent_checkpoint": {key: checkpoint[key] for key in ("path", "sha256")},
            "parent_config": checkpoint["config"], "parent_provenance": checkpoint["provenance"]}}
        second = execute("second", resume)
        self.assertEqual(second["completed_updates"], 2)
        self.assertEqual(second["progress"]["completed_rounds"], 2)
        self.assertEqual(second["progress"]["lifetime_updates"], 4)
        checkpoint = second["latest_checkpoint"]
        load = {**config, "inputs": {**config["inputs"],
            "parent_checkpoint": {key: checkpoint[key] for key in ("path", "sha256")},
            "parent_config": checkpoint["config"], "parent_provenance": checkpoint["provenance"]}}
        params, model_config = worker._parameters(load, fixture_only=True)
        trained, optimizer, _, _ = worker._load_parent(load, params, model_config, "cpu")
        self.assertTrue(trained.config.target_rank_only)
        self.assertEqual(trained.metadata[0].in_features, 49)
        self.assertTrue(optimizer.state)
        for name, value in parent_model.value.state_dict().items():
            self.assert_exact(trained.value.state_dict()[name], value)
        self.assertGreater(int(torch.count_nonzero(trained.history_stem.weight)), 0)
        self.assertGreater(int(torch.count_nonzero(trained.history_metadata.weight)), 0)
        assessment = worker.evaluate_diagnostic(trained,
            prepared["assessments"]["validation_development_komi13"], purpose="assessment",
            normalizer_sha256=refs["normalizer"]["sha256"], fixture_only=True, include_predictions=True)
        self.assertEqual(assessment["evaluated_rows"], 4)
        self.assertEqual(assessment["policy_count"], 4)
        self.assertEqual(len(assessment["predictions"]), 4)
