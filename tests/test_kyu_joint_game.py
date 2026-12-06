import base64
import copy
import gzip
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from go_fixtures import dense, ko_patches, ordinary_cases, point
from kenggo.checkpoints import file_hash, json_bytes
from kenggo.go import Game, PASS, digest, opponent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_cross_rank_game as cross
import kyu_joint_game as joint
import kyu_joint_human as human
from test_kyu_cross_rank_game import FREEZE, OPENING, ScriptedReferee, identity, probabilities, saved_native, slot


def joint_slot(*, same_rank=False, kenggo_color="B", recipe=None):
    s = slot(kenggo_color)
    s.update(stage="screen", method="mixed", panel="human_sl" if same_rank else "self",
             arms={"B": "mixture", "W": "mixture"}, recipes={"B": [["raw", 1000]], "W": [["raw", 1000]]})
    s["recipes"][kenggo_color] = recipe if recipe is not None else [["raw", 1000]]
    if same_rank:
        other = opponent(kenggo_color)
        s.update(weaker=s["stronger"], opening_actions=[], edge="11k")
        s["ranks"][other] = s["stronger"]
        s["arms"][other] = "human"
        s["recipes"][other] = None
    return s


class FixtureHuman:
    def identity(self):
        return {"inputs_sha256": human.INPUTS_SHA, "device": human.DEVICE, "version": human.ENGINE_VERSION,
                "git_hash": human.ENGINE_REVISION, "models": copy.deepcopy(human.MODELS),
                "pids": {"worker": os.getpid(), "human_engine": 4},
                "affinities": {name: [sorted(human.AFFINITY)] for name in ("worker", "human_engine")},
                "cuda_startup": (["Cuda backend thread 0: Found GPU " + human.DEVICE + " memory fixture"] * 2
                                 + [f"Cuda backend thread 0: Model version {m['version']} useFP16 = false useNHWC = true"
                                    for m in human.MODELS])}

    def probabilities(self, game, rank):
        values = list(map(float, probabilities(game)))
        self.last_query = {"weights_sha256": digest(values), "response_sha256": "a" * 64,
                           "human_policy_sha256": "b" * 64}
        return values


class JointGameTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.judge = ScriptedReferee()
        self.human = FixtureHuman()
        for name, implementation in (("_identity", identity), ("_native", saved_native)):
            p = patch.object(cross, name, implementation)
            p.start()
            self.addCleanup(p.stop)

    def worker(self, s):
        return joint.JointGameWorker(self.root, FREEZE, {s["id"]: s}, {r: probabilities for r in ("11k", "12k")},
                                     self.judge, human=self.human)

    def test_mixture_is_stable_and_independent_of_action_stream(self):
        recipe = [["raw", 300], ["greedy", 300], ["three", 400]]
        expected = [joint.component_for_ply(recipe, 187, i) for i in range(120)]
        self.assertEqual(set(component for component, _ in expected), {"raw", "greedy", "three"})
        self.assertTrue(all(component == ("raw" if draw < 300 else "greedy" if draw < 600 else "three")
                            for component, draw in expected))
        self.assertEqual(expected, [joint.component_for_ply(recipe, 187, i) for i in range(120)])
        self.assertNotEqual(expected, [joint.component_for_ply(recipe, 188, i) for i in range(120)])
        options = joint.JointGameWorker.options_for_game()
        for name in options:
            joint.validate_recipe([[name, 1000]], options)
            self.assertEqual(joint.component_for_ply([[name, 1000]], 187, 0), (name, None))
        for invalid in ([], [["raw", 999]], [["raw", 1], ["raw", 999]], [["unknown", 1000]],
                        [["raw", True], ["greedy", 999]], [["raw", 1000], ["greedy", 0]]):
            with self.subTest(recipe=invalid), self.assertRaises(ValueError):
                joint.validate_recipe(invalid, options)

    def test_probability_support_matches_full_rule_mask_on_capture_ko_suicide_and_dense_boards(self):
        ko = Game.from_fixture(ko_patches()).play("B", point(3, 4))
        self.assertIsNotNone(ko.position.ko)
        cases = [Game.new(), ko, Game.from_fixture(dense())]
        cases.extend(Game.from_fixture(case["board"]) for case in ordinary_cases()[:3])
        for game in cases:
            observed = tuple(cross._legal_sample_point(game.position, action) for action in range(PASS + 1))
            self.assertEqual(observed, game.legal_mask())

    def test_singletons_reproduce_original_sampling_and_search(self):
        board = Game.new(candidate_color="B")
        for action in OPENING:
            board = board.play(board.position.to_play, action)
        for arm in ("raw", "greedy", "three", "direct5", "direct8"):
            s = joint_slot(recipe=[[arm, 1000]])
            worker = self.worker(s)
            worker.scorer = lambda g: float(len(g.moves))
            def dense_policy(g):
                if arm not in joint.JOINT_EXTRA_ARMS:
                    return probabilities(g)
                weights = list(map(float, g.legal_mask()))
                n = sum(weights)
                return [w / n for w in weights]
            worker.policies["11k"] = dense_policy
            own_rng = random.Random(s["seeds"]["B"])
            oracle_rng = random.Random(s["seeds"]["B"])
            with self.subTest(arm=arm):
                decision = worker.choose(s, board, {"B": own_rng})
                prior = worker.choose_arm(s, board, {"B": oracle_rng}, arm)
                self.assertEqual(own_rng.getstate(), oracle_rng.getstate())
                self.assertEqual(decision["action"], prior["action"])
                self.assertEqual(decision["component"], arm)
                self.assertIsNone(decision["component_draw"])
                if arm == "raw":
                    self.assertEqual(decision["probabilities_f64le"], prior["probabilities_f64le"])
                else:
                    trace = decision["search"]
                    self.assertEqual(trace, prior["search"])
                    if arm in joint.JOINT_EXTRA_ARMS:
                        width = int(arm[6:])
                        self.assertEqual((trace["depth"], trace["score_queries"]), (1, width))
                        self.assertEqual([c["visits"] for c in trace["candidates"]], [1] * width)
                worker.verify_choice(s, board, decision, random.Random(s["seeds"]["B"]), worker.options)

    def test_human_sl_plays_from_empty_and_scores_from_kenggo_side_in_both_colors(self):
        for side in ("B", "W"):
            s = joint_slot(same_rank=True, kenggo_color=side, recipe=[["raw", 500], ["greedy", 500]])
            dispatch = self.worker(s).run(s)
            with patch.object(self.human, "probabilities", side_effect=AssertionError("Offline neural call")):
                receipt = joint.verify_joint_game(self.root, s, FREEZE, dispatch["receipt_sha256"], self.judge)
            self.assertTrue(receipt["verified"], receipt["failure"])
            self.assertEqual(receipt["result"], "W" if side == "W" else "L")
            self.assertEqual(receipt["identity"]["human"], self.human.identity())
            record = json.loads(gzip.decompress((self.root/"games"/s["id"]/"game.json.gz").read_bytes()))
            observed = [(r["color"], r["rank"], r["arm"]) for r in record["decisions"]]
            self.assertEqual(len(observed), receipt["plies"])
            self.assertEqual({(c, r, a) for c, r, a in observed},
                             {(side, "11k", "mixture"), (opponent(side), "11k", "human")})
            self.assertFalse(record["slot"]["opening_actions"])

    def test_self_play_retains_eight_moves_and_independently_verifies_both_recipes(self):
        s = joint_slot(recipe=[["greedy", 998], ["three", 2]])
        worker = self.worker(s)
        worker.scorer = lambda g: 1.0
        result = worker.run(s)
        receipt = joint.verify_joint_game(self.root, s, FREEZE, result["receipt_sha256"], self.judge)
        self.assertTrue(receipt["verified"], receipt["failure"])
        self.assertIsNone(receipt["identity"]["human"])
        record = json.loads(gzip.decompress((self.root/"games"/s["id"]/"game.json.gz").read_bytes()))
        self.assertEqual([a for _, a in record["moves"][:8]], OPENING)
        self.assertEqual(record["decisions"][0]["ply"], 8)
        self.assertEqual({r["rank"] for r in record["decisions"]}, {"11k", "12k"})

    def test_replay_rejects_changed_rule_rank_probability_query_and_process(self):
        s = joint_slot(same_rank=True, recipe=[["raw", 500], ["greedy", 500]])
        result = self.worker(s).run(s)
        directory = self.root / "games" / s["id"]
        receipt_path, game_path = directory / "receipt.json", directory / "game.json.gz"
        receipt = joint.verify_joint_game(self.root, s, FREEZE, result["receipt_sha256"], self.judge)
        original = json.loads(gzip.decompress(game_path.read_bytes()))
        row_index = next(i for i, r in enumerate(original["decisions"]) if r["component"] == "human")
        def change(mutation, row_index):
            record = copy.deepcopy(original)
            mutation(record["decisions"][row_index])
            game_path.write_bytes(gzip.compress(json_bytes(record)))
            saved = copy.deepcopy(receipt)
            saved["artifacts"]["game.json.gz"] = file_hash(game_path)
            receipt_path.write_bytes(json_bytes(saved))
            with self.assertRaises(ValueError):
                joint.verify_joint_game(self.root, s, FREEZE, file_hash(receipt_path), self.judge)
        change(lambda r: r.update(component="raw" if r["component"] != "raw" else "greedy"), 0)
        change(lambda r: r.update(component_draw=(r["component_draw"] + 1) % 1000), 0)
        change(lambda r: r.update(player_seed=99), 0)
        change(lambda r: r["human_context"].update(rank="1k"), row_index)
        change(lambda r: r["human_query"].update(weights_sha256="c"*64), row_index)
        def illegal_distribution(r):
            p = np.frombuffer(base64.b64decode(r["probabilities_f64le"]), dtype="<f8").copy()
            occupied = original["moves"][0][1]
            p *= .999999
            p[occupied] = .000001
            r["probabilities_f64le"] = base64.b64encode(p.tobytes()).decode()
            r["human_query"]["weights_sha256"] = digest(p.tolist())
        change(illegal_distribution, row_index)
        game_path.write_bytes(gzip.compress(json_bytes(original)))
        altered = copy.deepcopy(receipt)
        altered["artifacts"]["game.json.gz"] = file_hash(game_path)
        altered["identity"]["human"]["pids"]["worker"] += 1
        receipt_path.write_bytes(json_bytes(altered))
        with self.assertRaisesRegex(ValueError, "process identity"):
            joint.verify_joint_game(self.root, s, FREEZE, file_hash(receipt_path), self.judge)

    def test_missing_human_reply_counts_unverified_and_preserves_played_prefix(self):
        s = joint_slot(same_rank=True)
        with patch.object(self.human, "probabilities", side_effect=TimeoutError("fixture human timeout")):
            result = self.worker(s).run(s)
        row = joint.verify_joint_game(self.root, s, FREEZE, result["receipt_sha256"], self.judge)
        self.assertEqual((row["verified"], row["result"], row["plies"], row["failure"]["stage"]),
                         (False, "U", 1, "decision"))
        with self.assertRaises(FileExistsError):
            self.worker(s).run(s)
        with self.assertRaises(ValueError):
            joint.verify_joint_game(self.root, s, FREEZE, None, self.judge)
