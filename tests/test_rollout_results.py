import tempfile
import unittest
from pathlib import Path

from kenggo.checkpoints import file_hash, json_hash, save_json
from kenggo.go import digest
from kenggo.rollout_results import _block_evidence


class RolloutResultEvidenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.name = "p000-b000000"
        self.worker = self.root / self.name / "worker"
        self.matches = self.worker / "matches"
        self.matches.mkdir(parents=True)
        self.slot = {"id": "s00000000", "block_id": self.name}
        self.schedule = {"slots": [self.slot], "provenance": {"seed": 18}}
        self.source = {"commit": "a" * 40}
        self.pin = "b" * 64
        self.config = {"width": 3}
        self.job = {"status": "completed", "run_id": self.name, "device": None,
                    "command": ["python", "-m", "kenggo.rollout_pilot", "worker", str(self.root), self.pin, self.name]}

    def evidence(self):
        return _block_evidence(self.root, self.name, self.schedule, {"source": self.source}, self.pin, self.config)

    def add_verified_game(self):
        save_json(self.worker.parent / "job.json", self.job)
        path = self.matches / self.slot["id"]
        sgf = path.with_suffix(".sgf")
        sgf.write_text("(;SZ[19];B[aa])")
        initial = {"board": ["." * 19] * 19, "to_play": "B", "captured_black": 0, "captured_white": 0}
        moves = [["B", 0]]
        record = {"slot": self.slot, "state": {"initial": initial, "moves": moves}, "snapshot": "saved",
                  "actual_actions": 1, "sgf_sha256": file_hash(sgf)}
        record_pin = save_json(path.with_suffix(".json"), record)
        schedule_pin = save_json(self.matches / "schedule.json", self.schedule)
        auth = {"source": self.source, "config_file_sha256": json_hash(self.config),
                "schedule_sha256": digest(self.schedule), "schedule_file_sha256": schedule_pin,
                "provenance_sha256": json_hash(self.schedule["provenance"]),
                "records": {self.slot["id"]: {"record_sha256": record_pin, "sgf_sha256": file_hash(sgf)}}}
        auth_pin = save_json(self.worker / "evidence_authorization.json", auth)
        native = {"mode": "history", "board": initial["board"], "to_play": "B", "captures": {"B": 0, "W": 0},
                  "include_legal_mask": True, "moves": [{"color": "B", "action": 0}]}
        replay = {"actions": 1, "snapshot": "saved", "native_call": {"kind": "native", "query_sha256": json_hash(native)}}
        receipts = {"source": self.source, "schedule_sha256": json_hash(self.schedule), "authorization_sha256": auth_pin,
                    "verified": {self.slot["id"]: replay}, "errors": []}
        save_json(self.worker / "verification.json", receipts)
        return sgf, receipts

    def test_failed_worker_without_replay_contributes_no_verified_outcome(self):
        save_json(self.worker.parent / "job.json", dict(self.job, status="failed", reason="timed out"))
        records, errors, refs = self.evidence()
        self.assertEqual(records, {})
        self.assertEqual(errors, [{"stage": "worker", "error": "timed out"}])
        self.assertIn("job", refs)

    def test_changed_sgf_is_rejected_even_with_matching_record_and_native_receipt(self):
        sgf, _ = self.add_verified_game()
        self.assertEqual(set(self.evidence()[0]), {self.slot["id"]})
        sgf.write_text("(;SZ[19];B[ba])")
        with self.assertRaisesRegex(ValueError, "SGF differs"):
            self.evidence()

    def test_receipt_for_another_native_query_is_rejected(self):
        _, receipts = self.add_verified_game()
        receipts["verified"][self.slot["id"]]["native_call"]["query_sha256"] = "0" * 64
        save_json(self.worker / "verification.json", receipts, replace=True)
        with self.assertRaisesRegex(ValueError, "native query"):
            self.evidence()
