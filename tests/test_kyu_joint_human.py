from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from kenggo.go import Game, PASS, canonical, digest
from kenggo.katago_human import ReferenceError, human_policy_request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_joint_human as human


class HumanOpponentTests(unittest.TestCase):
    def test_recorded_context_reconstructs_both_ranks_and_movers(self):
        board = Game.new().play("B", 60).play("W", PASS)
        contexts = []
        for position in (board, board.play("B", 302)):
            for rank in ("12k", "1k"):
                recorded = human.human_context(position, rank)
                request = human_policy_request(position, rank, f"human-{rank}-{position.snapshot}")
                self.assertEqual(request["moves"][:2], [["B", "D16"], ["W", "pass"]])
                self.assertEqual(request["initialStones"], [])
                self.assertEqual(request["overrideSettings"],
                                 {"humanSLProfile": "rank_" + rank, "ignorePreRootHistory": False})
                self.assertEqual(recorded, {"color": position.position.to_play, "ply": len(position.moves),
                                            "rank": rank, "snapshot": position.snapshot,
                                            "inputs_sha256": digest(human.human_inputs()),
                                            "request_sha256": hashlib.sha256(
                                                (canonical(request) + "\n").encode()).hexdigest()})
                contexts.append(recorded["request_sha256"])
        self.assertEqual(len(set(contexts)), 4)
        self.assertEqual(human.human_inputs()["source_context"]["opponent_rank"], "same_as_profile")

    def test_rejects_other_contexts(self):
        for game, rank in ((Game.new(komi_halfpoints=1), "12k"), (Game.new(), "1d"),
                           (Game.from_fixture(["."*19]*19), "1k"),
                           (Game.new().play("B", PASS).play("W", PASS), "3k")):
            with self.subTest(game=game.origin, rank=rank), self.assertRaises(ReferenceError):
                human.human_context(game, rank)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}), self.assertRaises(ReferenceError):
            human.make_human()

    def test_online_response_yields_normalized_raw_policy_and_checks_for_stale_replies(self):
        board = Game.new().play("B", 60)
        policy = [0.0] * (PASS + 1)
        policy[60], policy[61], policy[PASS] = -1, 0.6, 0.4001
        request_id = "human-12k-" + board.snapshot
        reply = {"id": request_id, "turnNumber": 1, "isDuringSearch": False,
                 "rootInfo": {"currentPlayer": "W", "visits": 1, "humanWinrate": 0.5},
                 "policy": [1.0] + [0.0] * PASS, "humanPolicy": policy}
        client = human._HumanOpponent.__new__(human._HumanOpponent)
        process = client._process = Mock()
        process.cpu_seconds.return_value = 0
        native = (canonical(reply) + "\n").encode()
        process.exchange.return_value = native
        weights = client.probabilities(board, "12k")
        self.assertEqual(len(weights), PASS + 1)
        self.assertEqual(math.fsum(weights), 1.0)
        self.assertEqual((weights[0], weights[60], weights[61]), (0, 0, 0.6 / 1.0001))
        self.assertEqual(client.last_query, {"response_sha256": hashlib.sha256(native).hexdigest(),
                                           "human_policy_sha256": digest(policy),
                                           "weights_sha256": digest(weights)})
        self.assertEqual(json.loads(process.exchange.call_args.args[0])["id"], request_id)
        with self.assertRaises(ReferenceError):
            client.probabilities(board, "1k")
        process.close.assert_called_once()
        self.assertIsNone(client.last_query)
        with self.assertRaises(ReferenceError):
            client.probabilities(board, "12k")
        self.assertEqual(process.exchange.call_count, 2)

    def test_offline_identity_checks_both_models_cuda_device_and_cpu_affinity(self):
        roles = {"worker": 7, "human_engine": 8}
        prefix = "Cuda backend thread 0: "
        gpu = prefix + "Found GPU " + human.DEVICE + " memory 1234"
        startup = [gpu, prefix + "Model version 8 useFP16 = false useNHWC = false",
                   gpu, prefix + "Model version 15 useFP16 = false useNHWC = false"]
        ok = {"device": human.DEVICE, "inputs_sha256": human.INPUTS_SHA, "version": human.ENGINE_VERSION,
              "git_hash": human.ENGINE_REVISION, "models": deepcopy(human.MODELS),
              "cuda_startup": startup, "pids": roles,
              "affinities": {role: [sorted(human.AFFINITY)] for role in roles}}
        human.check_human_identity(ok)
        for mutate in (lambda d: d["models"][1].update(usesHumanSLProfile=False),
                       lambda d: d["models"][0].update(usingFP16="true"),
                       lambda d: d["affinities"].update(human_engine=[[0]]),
                       lambda d: d["pids"].update(human_engine=d["pids"]["worker"]),
                       lambda d: d["cuda_startup"].pop(),
                       lambda d: d["cuda_startup"].remove(gpu),
                       lambda d: d.update(inputs_sha256="0"*64)):
            invalid = deepcopy(ok)
            mutate(invalid)
            with self.assertRaises(ReferenceError):
                human.check_human_identity(invalid)
