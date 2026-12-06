from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kenggo.checkpoints import file_hash, json_bytes
from kenggo.go import Game, PASS, canonical, digest
from kenggo.katago_referee import PassDecision, RefereeDecision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_cross_rank_game as kr
import kyu_parallel_judge


FREEZE = "f" * 64
OPENING = [0, 360, 2, 358, 4, 356, 6, 354]


def slot(stronger_color="B"):
    other = "W" if stronger_color == "B" else "B"
    return {"id": "rank_only--12k-11k--o01--" + stronger_color.lower(), "panel": "rank_only",
            "edge": "12k-11k", "kind": "adjacent", "weaker": "12k", "stronger": "11k", "opening": 1,
            "opening_actions": OPENING, "opening_sha256": "8" * 64, "cohort": "sample",
            "stronger_color": stronger_color, "ranks": {stronger_color: "11k", other: "12k"},
            "arms": {"B": "raw", "W": "raw"}, "seeds": {"B": 11, "W": 7}}


def identity(referee):
    return {"device": kr.DEVICE, "checkpoint_sha256": kr.CHECKPOINT, "referee_sha256": kr.PROFILE_SHA256,
            "pids": {"worker": os.getpid(), "native": 2, "cuda_engine": 3},
            "affinities": {role: [sorted(kr.AFFINITY)] for role in ("worker", "cuda_engine", "native")}}


def saved_native(referee, game):
    return {"snapshot": game.snapshot, "actions": len(game.moves), "native_call": {"evidence": "fixture"}}


class ScriptedReferee:
    profile = SimpleNamespace(sha256=kr.PROFILE_SHA256)
    settings = {"pass_visits": [32, 128], "acceptable_gain": 0.5, "premature_gain": 1.0,
                "limits": {"cpu_seconds": 120, "wall_seconds": 180}}

    def _cpu(self):
        return 0.0

    def judge_pass(self, game):
        alt = next(i for i, legal in enumerate(game.legal_mask()[:-1]) if legal)
        runs = [{"visits": visits, "alternative": alt, "mover_gain_points": 0.0,
                 "pass_white_score_lead": 0.0, "alternative_white_score_lead": 0.0}
                for visits in self.settings["pass_visits"]]
        evidence = canonical({"snapshot": game.snapshot, "original": game.action_record(),
                              "status": "acceptable", "reason": "empirical_loss_below_threshold",
                              "method": "katago_pass_referee_v1", "profile_sha256": self.profile.sha256, "runs": runs})
        return PassDecision("acceptable", "empirical_loss_below_threshold", game.snapshot, (0.0, 0.0), evidence)

    def adjudicate(self, game):
        reason = "winner_stable_empirical_cleanup"
        evidence = canonical({"snapshot": game.snapshot, "status": "resolved", "reason": reason,
                              "profile_sha256": self.profile.sha256})
        return RefereeDecision("resolved", reason, game.snapshot, 7, evidence)

    def verify(self, game, evidence_json, *, authorized_hashes):
        if digest(json.loads(evidence_json)) not in authorized_hashes:
            raise ValueError("Missing fixture authorization")
        return self.adjudicate(game)

    def _call(self, kind, command, budget, evidence, visits):
        assert command["action"] == "clear_cache"
        return command


def probabilities(game):
    p = [0.0] * (PASS + 1)
    if len(game.moves) >= 10:
        p[PASS] = 1
    else:
        choices = [i for i, legal in enumerate(game.legal_mask()[:-1]) if legal][:2]
        for action, mass in zip(choices, (.6, .4), strict=True):
            p[action] = mass
    return p


class LiveIdentityTests(unittest.TestCase):
    def test_live_proc_masks_are_recorded_as_json_arrays(self):
        available = os.sched_getaffinity(0)
        mask = kr.AFFINITY if kr.AFFINITY <= available else {min(available)}
        with ExitStack() as stack:
            children = []
            for _ in range(3):
                proc = stack.enter_context(subprocess.Popen(
                    ["taskset", "-c", ",".join(map(str, sorted(mask))), sys.executable, "-c",
                     "import sys; print('ready', flush=True); sys.stdin.buffer.read(1)"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE))
                stack.callback(proc.terminate)
                self.assertEqual(proc.stdout.readline(), b"ready\n")
                children.append(proc)
            referee = SimpleNamespace(analysis=SimpleNamespace(cuda_device_verified=True, process=children[1]),
                                      native=SimpleNamespace(process=children[2]), profile=ScriptedReferee.profile,
                                      settings={"cuda_device_name": kr.DEVICE})
            stack.enter_context(patch.object(kr, "AFFINITY", mask))
            stack.enter_context(patch.object(kyu_parallel_judge, "AFFINITY", mask))
            stack.enter_context(patch.object(os, "getpid", return_value=children[0].pid))
            receipt = kr._identity(referee)
            self.assertEqual(receipt["affinities"], dict.fromkeys(("worker", "cuda_engine", "native"), [sorted(mask)]))
            self.assertEqual(receipt, json.loads(json.dumps(receipt)))


class CrossRankGameTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)
        self.judge = ScriptedReferee()
        for method, implementation in (("_identity", identity), ("_native", saved_native)):
            ctx = patch.object(kr, method, implementation)
            ctx.start()
            self.addCleanup(ctx.stop)

    def worker(self, *slots):
        return kr.GameWorker(self.root, FREEZE, {s["id"]: s for s in slots},
                             {"11k": probabilities, "12k": probabilities}, self.judge)

    def test_live_and_archived_pass_gains_have_the_same_perspective(self):
        board = Game.new()
        audit = self.worker(slot()).audit_pass(board)
        for row in (audit, json.loads(json_bytes(audit))):
            kr._check_pass(board, row, self.judge)
        audit["empirical"]["gains_points"] = (1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "perspective"):
            kr._check_pass(board, audit, self.judge)

    def test_color_swap_plays_dealt_prefix_and_audits_both_players(self):
        matches = [slot("B"), slot("W")]
        worker = self.worker(*matches)
        for s in matches:
            result = worker.run(s)
            receipt = kr.verify_game(self.root, s, FREEZE, result["receipt_sha256"], referee=self.judge)
            self.assertTrue(receipt["verified"])
            self.assertEqual(receipt["result"], "W" if s["stronger_color"] == "W" else "L")
            folder = self.root/"games"/s["id"]
            record = json.loads(gzip.decompress((folder/"game.json.gz").read_bytes()))
            self.assertEqual([a for _, a in record["moves"][:8]], OPENING)
            self.assertEqual([(x["color"], x["ply"]) for x in record["passes"]], [("B", 10), ("W", 11)])
            decision = record["decisions"][0]
            expected = Game.new(candidate_color=s["stronger_color"])
            for a in OPENING:
                expected = expected.play(expected.position.to_play, a)
            expected_action = random.Random(s["seeds"]["B"]).choices(range(PASS+1), weights=probabilities(expected), k=1)[0]
            self.assertEqual((decision["rank"], decision["action"]), (s["ranks"]["B"], expected_action))
            self.assertEqual(decision["snapshot"], expected.snapshot)
            with self.assertRaises(FileExistsError):
                worker.run(s)

    def test_own_rank_is_fixed_within_each_search_tree_and_changes_on_the_real_turn(self):
        s = slot()
        s["arms"] = {"B": "three", "W": "three"}
        worker = self.worker(s)
        worker.scorer = lambda game: 1.0
        observed = []
        def predict(rank, game):
            observed.append((rank, game.position.to_play))
            return probabilities(game)
        worker.policies = {rank: (lambda game, rank=rank: predict(rank, game)) for rank in ("11k", "12k")}
        board = Game.new(candidate_color=s["stronger_color"])
        for action in OPENING:
            board = board.play(board.position.to_play, action)
        for color in ("B", "W"):
            observed.clear()
            decision = worker.choose(s, board, {})
            self.assertEqual({rank for rank, _ in observed}, {s["ranks"][color]})
            self.assertEqual({mover for _, mover in observed}, {"B", "W"})
            self.assertEqual(decision["search"]["simulations"], 3)
            board = board.play(color, decision["action"])

    def test_referee_or_worker_failure_preserves_original_prefix_as_unverified_u(self):
        s = slot()
        worker = self.worker(s)
        with patch.object(self.judge, "judge_pass", side_effect=OSError("test judge fault")):
            out = worker.run(s)
        receipt = kr.verify_game(self.root, s, FREEZE, out["receipt_sha256"], referee=self.judge)
        self.assertFalse(receipt["verified"])
        self.assertEqual((receipt["result"], receipt["failure"]["stage"], receipt["pass_count"], receipt["pass_audits"]),
                         ("U", "pass", 1, 0))
        self.assertIn("match.sgf",receipt["artifacts"])
        with self.assertRaises(ValueError):
            kr.verify_game(self.root, dict(s, opening=2), FREEZE, out["receipt_sha256"], referee=self.judge)

    def test_ending_engine_failure_counts_as_fault_even_when_the_sgf_replays(self):
        def failed_ending(game):
            reason = "process_output_closed"
            evidence = canonical({"snapshot": game.snapshot, "status": "unresolved", "reason": reason,
                                  "profile_sha256": self.judge.profile.sha256})
            return RefereeDecision("unresolved", reason, game.snapshot, None, evidence)

        s = slot()
        with patch.object(self.judge, "adjudicate", side_effect=failed_ending):
            out = self.worker(s).run(s)
        row = kr.verify_game(self.root, s, FREEZE, out["receipt_sha256"], referee=self.judge)
        self.assertFalse(row["verified"])
        self.assertEqual((row["result"], row["failure"]["stage"]), ("U", "ending"))
        self.assertIn("process_output_closed", row["reason"])
        self.assertIn("native.json", row["artifacts"])

    def test_attempt_binds_original_writer_and_service_invocation(self):
        s = slot()
        invocation_id = "0123456789abcdef" * 2
        with patch.dict(os.environ, {"INVOCATION_ID": invocation_id}):
            out = self.worker(s).run(s)
        directory = self.root/"games"/s["id"]
        attempt_path = directory/"attempt.json"
        receipt_path = directory/"receipt.json"
        receipt = kr.verify_game(self.root, s, FREEZE, out["receipt_sha256"], referee=self.judge)
        self.assertEqual((receipt["pid"], receipt["invocation_id"], receipt["attempt_sha256"]),
                         (os.getpid(), invocation_id, file_hash(attempt_path)))
        attempt = json.loads(attempt_path.read_bytes())
        for key, substitute in (("pid", 17), ("invocation_id", "a"*32), ("id", "other"),
                                ("slot", dict(s, opening=3)), ("freeze_sha256", "c"*64)):
            with self.subTest(key=key):
                attempt_path.write_bytes(json_bytes(dict(attempt, **{key: substitute})))
                receipt_path.write_bytes(json_bytes(dict(receipt, attempt_sha256=file_hash(attempt_path))))
                with self.assertRaisesRegex(ValueError, "attempt"):
                    kr.verify_game(self.root, s, FREEZE, referee=self.judge)

    def test_offline_verification_rejects_forged_perspective_native_and_seeded_action(self):
        s = slot()
        worker = self.worker(s)
        out = worker.run(s)
        directory = self.root/"games"/s["id"]
        receipt_path = directory/"receipt.json"
        receipt = json.loads(receipt_path.read_bytes())
        original = dict(receipt)
        receipt["result"] = "W"
        receipt_path.write_bytes(json_bytes(receipt))
        with self.assertRaisesRegex(ValueError, "stronger side"):
            kr.verify_game(self.root, s, FREEZE, referee=self.judge)
        with self.assertRaisesRegex(ValueError, "expected hash"):
            kr.verify_game(self.root, s, FREEZE, out["receipt_sha256"], referee=self.judge)
        receipt_path.write_bytes(json_bytes(original))
        with patch.object(kr, "_native", return_value={}):
            with self.assertRaisesRegex(ValueError, "Native history"):
                kr.verify_game(self.root, s, FREEZE, referee=self.judge)
        game_path = directory/"game.json.gz"
        record = json.loads(gzip.decompress(game_path.read_bytes()))
        record["decisions"][0]["probabilities_f64le"] = record["decisions"][-1]["probabilities_f64le"]
        game_path.write_bytes(gzip.compress(json_bytes(record)))
        original["artifacts"]["game.json.gz"] = file_hash(game_path)
        receipt_path.write_bytes(json_bytes(original))
        with self.assertRaisesRegex(ValueError, "frozen player's policy or RNG"):
            kr.verify_game(self.root, s, FREEZE, referee=self.judge)
