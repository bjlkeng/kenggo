from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from kenggo.checkpoints import VERSION, file_hash, save_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_cross_rank_game as cross
import kyu_joint_evidence as evidence
import rank_gap_retrain_games as games
import rank_gap_retrain_gpu as gpu
from test_kyu_cross_rank_game import FREEZE, ScriptedReferee, identity, probabilities, saved_native
from test_kyu_gpu_batch import ArithmeticPolicy, ArithmeticWorker
from test_kyu_joint_game import FixtureHuman, joint_slot


def reference(path, value):
    return {"path": str(path), "sha256": save_json(path, value)}


def checkpoint(directory, weight, config, provenance, extra):
    directory.mkdir(parents=True)
    state = {"version": VERSION, "config_sha256": config["sha256"],
             "provenance_sha256": provenance["sha256"], "step": 250008}
    blob = directory / "state.pt"
    torch.save({**state, "model": {"test": torch.tensor([weight])}, "progress": extra}, blob)
    return reference(directory / "manifest.json", {**state, "file": blob.name, "sha256": file_hash(blob)})


class StoredReplies:
    artifacts = SimpleNamespace(model_config=gpu.MODEL)

    def predict_raw_batch(self, tensors):
        rank = int(tensors["ranks"].sum())
        return torch.full((1, 362), float(rank)), torch.tensor([0.0])


class ScriptedPolicy:
    client = StoredReplies()

    def __call__(self, game):
        return probabilities(game)


class MatchTests(unittest.TestCase):
    def test_matched_schedule_binds_order_both_player_seeds_and_openings(self):
        config = games.read(games.CONFIG)
        deck = [{"opening": i, "cohort": "a" if i % 2 else "b", "actions": list(range(8)),
                 "d4_sha256": games.digest(i)} for i in range(1, 115)]
        old = {"protocol": config, "openings": deck,
               "recipes": {games.METHOD: {f"{i}k": [["greedy", 1000]] for i in range(1, 13)}}}
        slots = games.make_slots(old, "confirm", [games.METHOD], 50, offset=4)
        pin = games.digest(slots)
        schedule = {"audit": {"slots_sha256": pin}, "slots": [s["id"] for s in slots]}
        summary = {"method": games.METHOD, "schedule_sha256": games.OLD_REFS["old_schedule"]["sha256"],
                   "rows": [{"id": s["id"]} for s in slots]}
        with patch.object(games, "SLOT_SHA", pin):
            self.assertEqual(games.matched_slots(old, schedule, summary), slots)
            self.assertEqual(len({v for s in slots for v in s["seeds"].values()}), 4600)
            self.assertTrue(all(len(s["opening_actions"]) == (0 if s["panel"] == "sl" else 8) for s in slots))
            for field in ("seed_domain", "opening", "mixture", "order"):
                changed, shuffled = deepcopy(old), deepcopy(schedule)
                if field == "seed_domain":
                    changed["protocol"]["seed_domain"] = "wrong"
                elif field == "opening":
                    changed["openings"][22]["actions"][0] = 51
                elif field == "mixture":
                    changed["recipes"][games.METHOD]["3k"] = [["raw", 1000]]
                else:
                    shuffled["slots"][0], shuffled["slots"][1] = shuffled["slots"][1], shuffled["slots"][0]
                with self.subTest(field=field), self.assertRaises(ValueError):
                    games.matched_slots(changed, shuffled, summary)

    def test_repackaging_old_weights_as_a_new_training_checkpoint_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            normalizer = reference(root / "normalizer", {"fixture": True})
            additions = reference(root / "additions", {"fixture": True})
            config = reference(root / "config", {"parameters": {"model": gpu.MODEL.to_dict()},
                               "inputs": {"normalizer": normalizer, "additions": additions,
                                          "examples": {"sha256": "7" * 64}}})
            provenance = reference(root / "provenance", {"test": "new"})
            old = checkpoint(root / "old", 3.25, config, provenance, "old")
            copied = checkpoint(root / "training/checkpoints/copy", 3.25, config, provenance, "new")
            new = checkpoint(root / "training/checkpoints/new", 3.5, config, provenance, "new")
            def selection(ref):
                final = {"interval": 12, "updates": 93756, "lifetime_updates": 250008,
                         "checkpoint": ref, "config": config, "provenance": provenance}
                return {**final, "intervals": [None] * 12 + [reference(root / ref["sha256"], final)],
                        "status": "completed", "original_interval_12": old, "additions": additions,
                        "normalizer": normalizer}

            result = gpu.selected_policy(root, selection(new), old)
            self.assertNotEqual(result["weights_sha256"], result["old_weights_sha256"])
            for invalid in (old, copied):
                with self.subTest(ref=invalid), self.assertRaises(ValueError):
                    gpu.selected_policy(root, selection(invalid), old)

    def test_signed_partial_block_replays_new_worker_and_keeps_missing_and_faults_unresolved(self):
        with TemporaryDirectory() as tmp:
            matches = Path(tmp)
            first = joint_slot(same_rank=True)
            second = dict(joint_slot(same_rank=True, kenggo_color="W"), id="unstarted")
            fault = dict(first, id="human-fault")
            slots = [first, second, fault]
            folder = matches / "blocks/0001"
            (folder / "receipts").mkdir(parents=True)
            plan = {"freeze_sha256": FREEZE, "invocation": "fixture", "preflight_sha256": "f" * 64,
                    "offset": 0, "slots": [s["id"] for s in slots]}
            games.create(folder / "plan.json", plan)
            plan_pin = file_hash(folder / "plan.json")
            judge = ScriptedReferee()
            judge.analysis = None
            player = ScriptedPolicy()
            broker = {"checkpoint_sha256": "a" * 64, "probes": gpu.probe(player.client), "pid": os.getpid() + 1}
            self.assertNotEqual(broker["probes"]["12k"], broker["probes"]["1k"])
            factory = gpu.RetrainedFactory(str(matches), FREEZE, slots, broker)
            worker = factory.make_worker({s["id"]: s for s in slots}, {"11k": player}, judge)
            worker.human = FixtureHuman()
            live_identity = lambda ref, cp: {**identity(ref), "checkpoint_sha256": cp}
            serial = lambda **opts: nullcontext(SimpleNamespace(map=map))
            with (patch.object(cross, "_identity", live_identity), patch.object(cross, "_native", saved_native),
                  patch.dict(os.environ, {"INVOCATION_ID": "fixture"}), patch.object(games, "ProcessPoolExecutor", serial),
                  patch.object(evidence, "checker", judge, create=True)):
                with patch.object(gpu, "probe", return_value={"12k": "wrong"}), self.assertRaisesRegex(ValueError, "live policy"):
                    worker.warm()
                worker.warm()
                completed = worker.run(first)
                games.save_result(folder, plan_pin, slots, 0, completed, os.getpid(), .5)
                with patch.object(worker.human, "probabilities", side_effect=TimeoutError("human reply timeout")):
                    failed = worker.run(fault)
                games.save_result(folder, plan_pin, slots, 2, failed, os.getpid(), .25)
                with self.assertRaises(FileExistsError):
                    worker.run(first)
                with self.assertRaises(FileExistsError):
                    games.save_result(folder, plan_pin, slots, 0, completed, os.getpid(), .6)
                with patch.object(gpu, "probe", side_effect=AssertionError("No inference in replay")):
                    rows = games.replay_block(matches, folder, slots, 0, FREEZE, "fixture", broker, "f" * 64)
                self.assertFalse((folder / "done.json").exists())
                self.assertEqual([(r["verified"], r["outcome"]) for r in rows], [(True, "L"), (False, "U"), (False, "U")])
                self.assertEqual(rows[1]["reason"], "not_started")
                self.assertEqual(rows[2]["status"], "fault")
                self.assertEqual(rows[2]["receipt_sha256"], failed["receipt_sha256"])
                wrong = {**broker, "checkpoint_sha256": cross.CHECKPOINT}
                changed = games.replay_block(matches, folder, slots, 0, FREEZE, "fixture", wrong, "f" * 64)
                self.assertEqual([r["outcome"] for r in changed], ["U", "U", "U"])
                self.assertEqual(changed[0]["reason"], "evidence_verification_error")
                (folder / "receipts" / (first["id"] + ".json")).unlink()
                self.assertEqual(games.missing(matches, first)["reason"], "unsigned_original")

    def test_pool_seals_returned_rows_with_the_actual_worker(self):
        observed = []
        report = games.run_pool(ArithmeticPolicy(), ArithmeticWorker, [5, 7], workers=1, max_batch=1,
                                on_result=lambda *r: observed.append(r))
        self.assertEqual([(i, row) for i, row, _, _ in observed], list(enumerate(report["rows"])))
        self.assertEqual({pid for _, _, pid, _ in observed}, set(report["worker_pids"]))
        self.assertTrue(all(cpu >= 0 for _, _, _, cpu in observed))
        self.assertEqual(sum(cpu for _, _, _, cpu in observed), sum(report["worker_cpu_s"]))

    def test_settled_service_killed_before_startup_keeps_its_costs_and_all_2300_slots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            matches, ops = root / "matches", root / "operations"
            matches.mkdir()
            ops.mkdir()
            source = reference(ops / "source-matches.json", {"phase": "matches", "path": str(root)})
            request = reference(ops / "submit-matches.json", {"phase": "matches", "unit": games.UNIT,
                                "source_sha256": source["sha256"], "input_sha256": FREEZE})
            reference(ops / "started-matches.json", {"request_sha256": request["sha256"], "boot_id": "boot",
                      "systemd": {"InvocationID": "one"}})
            costs = {"phase": "matches", "unit": games.UNIT, "invocation_id": "one", "boot_id": "boot",
                     "result": "timeout", "cpu_seconds": 1.4, "gpu_reservation_seconds": 2.0}
            costref = reference(matches / "service-costs.json", costs)
            slots = [{"id": f"scheduled-{i}"} for i in range(2300)]
            frozen = {"selected": source, "checkpoint": request, "weights_sha256": "b" * 64}
            with (patch.object(games, "inputs", return_value=(frozen, slots)),
                  patch.object(games, "unit_fields", return_value={"LoadState": "not-found"}),
                  patch.object(os, "sched_getaffinity", return_value=set(games.CPUS))):
                pin = games.verify(root, FREEZE)
                self.assertEqual(games.verify(root, FREEZE), pin)
            result = games.read(matches / "verified.json", pin)
            self.assertEqual(result["outcomes"], {"U": 2300})
            self.assertEqual(result["attempted"], 0)
            self.assertEqual(result["service_costs_sha256"], costref["sha256"])
            self.assertEqual(result["stop_reason"], "process_ended_without_stop")
            self.assertEqual([r["id"] for r in result["rows"]], [s["id"] for s in slots])


if __name__ == "__main__":
    unittest.main()
