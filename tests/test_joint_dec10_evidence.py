from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_joint_continuation_evidence as predecessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_continuation import evidence, resumed_evidence as resumed
from kyu_cross_rank_runtime import CPUS, create, fingerprint, read


class ResumedEvidenceTests(unittest.TestCase):
    def setUp(self):
        old = predecessor.ContinuationEvidenceTests()
        self.addCleanup(old.doCleanups)
        old.setUp()
        self.old = old
        self.parent, self.previous, self.run = old.parent, old.run, old.root / "resume"
        self.screen, self.pin = old.screen, old.pin
        self.args = (self.parent, self.previous, self.run, self.pin)
        self.inv = "c" * 32
        signed = old.first_block()
        self.signed = old.game(self.previous, self.screen[3], old.inv, "signed")
        old.sign_first(signed, self.signed)
        unfinished = self.previous / "blocks/0002"
        unfinished.mkdir()
        self.plan(unfinished, self.previous, old.inv, self.screen[4:8], offset=1)
        self.unsigned = old.game(self.previous, self.screen[4], old.inv, "unsigned")
        self.partial = old.game(self.previous, self.screen[6], old.inv, "partial")
        for name in ("accounting", "schedules"):
            (self.previous / name).mkdir()
        for name in (resumed.STOP_SNAPSHOT, "launch-request-v2.json", "progress.json"):
            create(self.previous / name, {"invocation": old.inv})
        account = self.previous / "accounting" / f"service-{old.inv}.json"
        create(account, {"freeze_sha256": self.pin, "invocation": old.inv, "service": {"MainPID": "0",
               "InvocationID": old.inv, "NRestarts": "0", "Result": "signal"},
               "launch_request_sha256": fingerprint(self.previous / "launch-request-v2.json"),
               "remainder_sha256": fingerprint(self.previous / "remainder.json")})
        costs = self.previous / "owner-stop-costs-v1.json"
        create(costs, {"freeze_sha256": self.pin,
               "production": {"invocation": old.inv, **predecessor.artifact(account, self.previous)},
               "original": predecessor.artifact(self.parent / "cost-checkpoint.json", self.parent),
               "failed_startup": {"invocation": "d" * 32}})
        self.enterContext(patch.multiple(resumed, PREVIOUS_INVOCATION=old.inv, PREVIOUS_COSTS_SHA256=fingerprint(costs),
                                         PREVIOUS_ARCHIVE_SHA256=resumed._archive_hash(self.previous)))
        self.replay = self.enterContext(patch.object(evidence, "replay_block", side_effect=AssertionError("extra replay")))
        self.remainder = resumed.prepare(*self.args)

    def plan(self, folder, directory, inv, slots, offset):
        create(folder / "plan.json", {"freeze_sha256": self.pin, "invocation": inv, "stage": "screen",
               "offset": offset, "slots": [s["id"] for s in slots],
               "schedule_sha256": fingerprint(directory / "remainder.json")})

    def first_block(self, slots=None, offset=0):
        self.old.origin(self.run, self.inv)
        folder = self.run / "blocks/0001"
        folder.mkdir(parents=True)
        segment = [self.screen[5], self.screen[7]] if slots is None else slots
        self.plan(folder, self.run, self.inv, segment, offset)
        return folder, segment

    def sign(self, folder, slots, *, native_error=False):
        rows = [self.old.game(self.run, s, self.inv, "signed") for s in slots]
        plan_pin = fingerprint(folder / "plan.json")
        create(folder / "done.json", {"plan_sha256": plan_pin, "execution": {
            "worker_affinities": [CPUS] * min(4, len(slots)), "batch_histogram": {"1": len(slots)},
            "rows": [{"id": r["id"], "receipt_sha256": r["receipt_sha256"]} for r in rows]}})
        if native_error:
            first = rows[0]
            rows[0] = {"id": first["id"], "verified": False, "outcome": "U", "reason": "evidence_verification_error",
                       "error": "ValueError: replay failed", "receipt_sha256": first["receipt_sha256"],
                       "worker_wall_s": None, "placement_ok": None}
        create(folder / "verified.json", {"freeze_sha256": self.pin, "plan_sha256": plan_pin,
               "done_sha256": fingerprint(folder / "done.json"), "rows": rows})
        return rows

    def test_preserves_actual_attempts_and_noncontiguous_never_started_slots(self):
        _, screen, rows, remaining = resumed.baseline(*self.args)
        original = [s["id"] for s in screen[:3]]
        previous = [s["id"] for s in (screen[3], screen[4], screen[6])]
        self.assertEqual(self.remainder["original_attempted"], original)
        self.assertEqual(self.remainder["previous_attempted"], previous)
        self.assertEqual(list(rows), original + previous)
        self.assertEqual([rows[k] for k in previous], [self.signed, self.unsigned, self.partial])
        self.assertEqual(rows[self.unsigned["id"]]["outcome"], "U")
        self.assertTrue(read(self.previous / "games" / self.unsigned["id"] / "receipt.json")["verified"])
        self.assertEqual(remaining, [screen[5], screen[7], *screen[8:]])
        self.assertEqual(self.remainder["screen_block_sizes"][:3], [2, 4, 4])
        self.assertEqual(self.remainder["attempted"], list(rows))
        self.assertEqual(self.remainder["remaining"], [s["id"] for s in remaining])
        self.assertEqual(resumed.continued_rows(*self.args, replay=True, settled_invocation=self.inv), (screen, rows))
        self.replay.assert_not_called()

    def test_refuses_reused_attempt_outside_original_block_or_bad_offset(self):
        for slots, offset in (([self.screen[4], self.screen[7]], 0), ([self.screen[5], self.screen[8]], 0),
                              ([self.screen[5], self.screen[7]], 2)):
            with self.subTest(slots=slots, offset=offset):
                path = self.run / "blocks/0001"
                if path.exists():
                    (path / "plan.json").unlink()
                    self.plan(path, self.run, self.inv, slots, offset)
                else:
                    self.first_block(slots, offset)
                with self.assertRaisesRegex(ValueError, "eligible original slots"):
                    resumed.continued_rows(*self.args)

    def test_new_signed_rows_are_replayed_against_both_stopped_invocations(self):
        folder, slots = self.first_block()
        signed = self.sign(folder, slots)
        self.replay.side_effect = None
        self.replay.return_value = signed
        formal, rows = resumed.continued_rows(*self.args, replay=True)
        self.replay.assert_called_once_with(self.run, self.pin, slots, folder)
        self.assertEqual(formal, self.screen)
        self.assertEqual([rows[s["id"]] for s in slots], signed)
        self.assertEqual(len(rows), len(self.remainder["attempted"]) + len(slots))
        self.replay.return_value = [dict(signed[0], outcome="L"), signed[1]]
        with self.assertRaisesRegex(ValueError, "Fresh replay differs"):
            resumed.continued_rows(*self.args, replay=True)

    def test_unsigned_new_receipt_and_unstarted_slot_are_both_unresolved(self):
        _, slots = self.first_block()
        self.old.game(self.run, slots[0], self.inv, "unsigned")
        self.replay.side_effect = resumed._unsigned_rows
        _, rows = resumed.continued_rows(*self.args)
        self.assertEqual([rows[s["id"]]["reason"] for s in slots], ["missing_block_signature", "not_started"])
        self.assertTrue(all(rows[s["id"]]["outcome"] == "U" for s in slots))

    def test_freshly_reproduced_native_error_keeps_the_signed_game_unresolved(self):
        folder, slots = self.first_block()
        signed = self.sign(folder, slots, native_error=True)
        self.replay.side_effect = None
        self.replay.return_value = signed
        _, rows = resumed.continued_rows(*self.args)
        self.replay.assert_called_once_with(self.run, self.pin, slots, folder)
        self.assertEqual(rows[slots[0]["id"]], signed[0])
        (self.run / "games" / slots[0]["id"] / "moves.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed moves.jsonl"):
            resumed.continued_rows(*self.args, replay=True)

    def test_detects_historical_journal_changed_without_any_new_attempt(self):
        journal = self.previous / "games" / self.partial["id"] / "moves.jsonl"
        journal.write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "owner-stop archive"):
            resumed.baseline(*self.args)

    def test_forbids_earlier_service_identity_and_orphan_attempts(self):
        for previous in (self.old.old, self.old.inv, "d" * 32):
            with self.assertRaisesRegex(ValueError, "fresh service invocation"):
                resumed.continued_rows(*self.args, settled_invocation=previous)
        (self.run / "games" / self.screen[5]["id"]).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "eligible dispatch"):
            resumed.continued_rows(*self.args)

    def test_refuses_existing_remainders_overlapping_directories_and_changed_settlement(self):
        with self.assertRaises(FileExistsError):
            resumed.prepare(*self.args)
        with self.assertRaisesRegex(ValueError, "separate directories"):
            resumed.prepare(self.parent, self.previous, self.previous / "resume", self.pin)
        costs = self.previous / "owner-stop-costs-v1.json"
        costs.write_bytes(costs.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            resumed.baseline(*self.args)
