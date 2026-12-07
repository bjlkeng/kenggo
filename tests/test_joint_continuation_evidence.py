from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_continuation import evidence
from kyu_cross_rank_runtime import CPUS, create, fingerprint, read
from kyu_joint_evidence import admit


def artifact(path, root):
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": fingerprint(path)}


class ContinuationEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch("kyu_cross_rank_runtime.os.fsync"))
        self.parent, self.run = self.root / "original", self.root / "continuation"
        self.old, self.inv = "a" * 32, "b" * 32
        for name in ("games", "schedules", "invocations", "publication", "accounting", "blocks/0001"):
            (self.parent / name).mkdir(parents=True)
        cfg = {"controls": ["raw", "legacy"], "candidate_order": ["direct_strong", "graduated"],
               "screen_pairs": [1, 2], "confirm_pairs": [1, 2], "block_size": 4, "seed_domain": "fixture"}
        methods = cfg["controls"] + cfg["candidate_order"]
        self.frozen = {"protocol": cfg, "recipes": {m: {f"{i}k": [["raw", 1000]] for i in range(1, 13)}
                       for m in methods}, "openings": [{"opening": i, "cohort": str(i % 2), "actions": [],
                       "d4_sha256": str(i) * 64} for i in range(1, 7)]}
        create(self.parent / "freeze.json", self.frozen)
        self.pin = fingerprint(self.parent / "freeze.json")
        self.origin(self.parent, self.old)
        create(self.parent / "launch-request.json", {"freeze_sha256": self.pin})
        account = self.parent / "accounting" / f"service-{self.old}.json"
        create(account, {"invocation": self.old, "freeze_sha256": self.pin,
                         "launch_request_sha256": fingerprint(self.parent / "launch-request.json")})
        create(self.parent / "cost-checkpoint.json", {"screen_pairs_total": 2})
        create(self.parent / "blocks/0001/plan.json", {"invocation": self.old})
        inputs = self.root / "inputs.json"
        create(inputs, {"receipts": [artifact(self.parent / "origin.json", self.root)]})

        slots = []
        for name, stage, offset in (("00-probe", "probe", 0), ("01-screen-gate", "screen", 0),
                                    ("02-screen-tail", "screen", 1)):
            slots.extend(admit(self.parent, self.frozen, self.pin, name,
                         {"stage": stage, "methods": [] if stage == "probe" else methods,
                          "pairs": 2 if stage == "probe" else 1, "offset": offset}))
        self.screen = [s for s in slots if s["stage"] == "screen"]
        signed, unsigned, incomplete = self.screen[:3]
        originals, prefixes = [], []
        for slot in slots:
            key = slot["id"]
            if slot["stage"] == "probe" or slot == signed:
                row = self.game(self.parent, slot, self.old, "signed")
            elif slot in (unsigned, incomplete):
                row = self.game(self.parent, slot, self.old, "unsigned" if slot == unsigned else "partial")
                journal = self.parent / "games" / key / "moves.jsonl"
                prefixes.append({"id": key, "journal_sha256": fingerprint(journal)})
            else:
                row = {"id": key, "outcome": "U", "verified": False, "reason": "not_started"}
            originals.append(row)
        self.originals = {r["id"]: r for r in originals}
        prefixes_path = self.parent / "unsigned-prefix-native-v1.json"
        create(prefixes_path, {"rows": prefixes})
        summary = self.parent / "publication/summary-v1.json"
        admissions = sorted((self.parent / "schedules").glob("*.json"))
        create(summary, {"freeze_sha256": self.pin, "verification": {"verification_errors": []},
                         "screen_lock": None, "confirmation_budget": None, "production_stop": {
                             "invocation": self.old, "accounting": artifact(account, self.parent)},
                         "admissions": [artifact(p, self.parent) for p in admissions],
                         "original_games": originals})
        manifest = self.root / "results.json"
        create(manifest, {"freeze_sha256": self.pin, "summary": artifact(summary, self.root),
                          "original_blocks": [artifact(self.parent / "blocks/0001/plan.json", self.root)],
                          "stage_receipts": [artifact(self.parent / "cost-checkpoint.json", self.root)],
                          "settled_service": [artifact(account, self.root)],
                          "input_manifest": artifact(inputs, self.root),
                          "quality_checks": [artifact(prefixes_path, self.root)]})
        self.enterContext(patch.multiple(evidence, ROOT=self.root, MANIFEST=manifest,
                          MANIFEST_SHA256=fingerprint(manifest), SUMMARY_SHA256=fingerprint(summary)))
        self.remainder = evidence.prepare(self.parent, self.run, self.pin)

    def origin(self, folder, inv):
        (folder / "invocations").mkdir(exist_ok=True)
        data = {"invocation": inv, "freeze_sha256": self.pin}
        create(folder / "origin.json", data)
        create(folder / "invocations" / f"{inv}.json", data)

    def game(self, root, slot, inv, kind):
        folder = root / "games" / slot["id"]
        folder.mkdir(parents=True)
        identity = {"id": slot["id"], "slot": slot, "slot_sha256": evidence.json_hash(slot),
                    "freeze_sha256": self.pin, "invocation_id": inv}
        create(folder / "attempt.json", identity)
        (folder / "moves.jsonl").write_bytes(b"[]\n")
        row = {"id": slot["id"], "outcome": "U", "verified": False, "placement_ok": None, "worker_wall_s": None,
               "reason": "attempt_without_final_receipt"}
        if kind == "partial":
            return row
        receipt = {**identity, "verified": True, "result": "W", "reason": "fixture_win", "plies": 1,
                   "identity": {"worker": 9}, "wall_s": 2.5, "attempt_sha256": fingerprint(folder / "attempt.json"),
                   "artifacts": {"moves.jsonl": fingerprint(folder / "moves.jsonl")}}
        create(folder / "receipt.json", receipt)
        row.update(receipt_sha256=fingerprint(folder / "receipt.json"), reason="missing_block_signature")
        if kind == "signed":
            row.update(outcome="W", verified=True, reason="fixture_win", plies=1, placement_ok=True,
                       worker_wall_s=2.5, sgf_sha256=None)
        return row

    def first_block(self, slots=None):
        self.origin(self.run, self.inv)
        folder = self.run / "blocks/0001"
        folder.mkdir(parents=True)
        keys = slots if slots is not None else [self.screen[3]["id"]]
        create(folder / "plan.json", {"freeze_sha256": self.pin, "invocation": self.inv, "stage": "screen",
               "offset": 0, "slots": keys, "schedule_sha256": fingerprint(self.run / "remainder.json")})
        return folder

    def sign_first(self, folder, row):
        plan = fingerprint(folder / "plan.json")
        create(folder / "done.json", {"plan_sha256": plan, "execution": {"worker_affinities": [CPUS],
               "batch_histogram": {"1": 1}, "rows": [{"id": row["id"], "receipt_sha256": row["receipt_sha256"]}]}})
        create(folder / "verified.json", {"freeze_sha256": self.pin, "plan_sha256": plan,
                                          "done_sha256": fingerprint(folder / "done.json"), "rows": [row]})

    def test_historical_attempts_stay_untouched_including_unsigned_worker_win(self):
        frozen, screen, rows, remaining = evidence.baseline(self.parent, self.run, self.pin)
        attempts = [s["id"] for s in self.screen[:3]]
        self.assertEqual(list(rows), attempts)
        self.assertEqual([rows[key] for key in attempts], [self.originals[key] for key in attempts])
        self.assertEqual(rows[attempts[1]]["outcome"], "U")
        self.assertEqual(rows[attempts[2]]["reason"], "attempt_without_final_receipt")
        self.assertEqual(remaining, self.screen[3:])
        self.assertEqual(self.remainder["technical_probes"], 8)
        self.assertEqual(fingerprint(self.parent / "freeze.json"), fingerprint(self.run / "freeze.json"))
        size = frozen["protocol"]["block_size"]
        groups = list(evidence.dispatch_segments(screen, set(self.remainder["remaining"]), size))
        self.assertEqual(groups[:2], [(0, screen[3:4]), (1, screen[4:8])])
        self.assertEqual([slot for _, segment in groups for slot in segment], remaining)
        with self.assertRaises(FileExistsError):
            evidence.prepare(self.parent, self.run, self.pin)

    def test_rejects_dispatch_of_original_unsigned_attempt(self):
        self.first_block([self.screen[1]["id"]])
        with self.assertRaisesRegex(ValueError, "eligible original slots"):
            evidence.continued_rows(self.parent, self.run, self.pin)

    def test_unplanned_game_directory_is_rejected_even_without_receipt(self):
        (self.run / "games" / self.screen[0]["id"]).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "eligible dispatch"):
            evidence.continued_rows(self.parent, self.run, self.pin)

    def test_signed_continuation_keeps_all_originals_and_detects_altered_result(self):
        folder = self.first_block()
        row = self.game(self.run, self.screen[3], self.inv, "signed")
        self.sign_first(folder, row)
        slots, rows = evidence.continued_rows(self.parent, self.run, self.pin)
        self.assertEqual(slots, self.screen)
        self.assertEqual(rows, {**{s["id"]: self.originals[s["id"]] for s in self.screen[:3]}, row["id"]: row})
        receipt = read(folder / "verified.json")
        receipt["rows"][0]["outcome"] = "L"
        (folder / "verified.json").unlink()
        create(folder / "verified.json", receipt)
        with self.assertRaisesRegex(ValueError, "Archived verification"):
            evidence.continued_rows(self.parent, self.run, self.pin)
        with patch.object(evidence, "replay_block", return_value=[row]) as replay:
            with self.assertRaisesRegex(ValueError, "Fresh replay"):
                evidence.continued_rows(self.parent, self.run, self.pin, replay=True)
            replay.assert_called_once()

    def test_interrupted_continuation_keeps_a_completed_unsigned_win_unresolved(self):
        self.first_block()
        row = self.game(self.run, self.screen[3], self.inv, "unsigned")
        with patch.object(evidence, "replay_block", return_value=[row]) as replay:
            _, rows = evidence.continued_rows(self.parent, self.run, self.pin)
        replay.assert_called_once()
        self.assertEqual(rows[row["id"]]["reason"], "missing_block_signature")
        self.assertEqual(rows[row["id"]]["outcome"], "U")
        self.assertNotIn(self.screen[4]["id"], rows)

    def test_duplicate_plan_cannot_reuse_a_continued_game(self):
        first = self.first_block()
        row = self.game(self.run, self.screen[3], self.inv, "signed")
        self.sign_first(first, row)
        second = self.run / "blocks/0002"
        second.mkdir()
        duplicate = read(first / "plan.json")
        duplicate["offset"] = 1
        create(second / "plan.json", duplicate)
        with self.assertRaisesRegex(ValueError, "eligible original slots"):
            evidence.continued_rows(self.parent, self.run, self.pin)

    def test_stop_before_a_plan_or_attempt_is_published(self):
        first = self.first_block()
        plan = read(first / "plan.json")
        (first / "plan.json").unlink()
        _, rows = evidence.continued_rows(self.parent, self.run, self.pin)
        self.assertEqual(len(rows), 3)
        create(first / "plan.json", plan)
        key = self.screen[3]["id"]
        (self.run / "games" / key).mkdir(parents=True)
        partial = {"id": key, "verified": False, "outcome": "U", "reason": "attempt_without_final_receipt",
                   "worker_wall_s": None, "placement_ok": None}
        with patch.object(evidence, "replay_block", return_value=[partial]):
            _, rows = evidence.continued_rows(self.parent, self.run, self.pin)
        self.assertEqual(rows[key], partial)

    def test_confirmation_requires_the_complete_signed_screen(self):
        self.origin(self.run, self.inv)
        (self.run / "schedules").mkdir()
        methods = self.frozen["protocol"]["controls"]
        create(self.run / "selection.json", {"freeze_sha256": self.pin, "selected": None})
        create(self.run / "confirmation-budget.json", {"freeze_sha256": self.pin, "methods": methods, "pairs": 1,
               "selection_sha256": fingerprint(self.run / "selection.json")})
        admit(self.run, self.frozen, self.pin, "03-confirm",
              {"stage": "confirm", "methods": methods, "pairs": 1, "offset": 0})
        with self.assertRaisesRegex(ValueError, "before screening finished"):
            evidence.continued_rows(self.parent, self.run, self.pin)

    def test_atomic_confirmation_temp_is_never_an_admission(self):
        schedules = self.run / "schedules"
        schedules.mkdir()
        temp = schedules / ".writing-5g0ob19o"
        temp.write_bytes(b'{"unfinished"')
        self.assertEqual(evidence._confirmation(self.run, self.frozen, self.pin), [])
        methods = self.frozen["protocol"]["controls"]
        create(self.run / "selection.json", {"freeze_sha256": self.pin, "selected": None})
        create(self.run / "confirmation-budget.json", {"freeze_sha256": self.pin, "methods": methods, "pairs": 1,
               "selection_sha256": fingerprint(self.run / "selection.json")})
        slots = admit(self.run, self.frozen, self.pin, "03-confirm",
                      {"stage": "confirm", "methods": methods, "pairs": 1, "offset": 0})
        temp.unlink()
        temp.hardlink_to(schedules / "03-confirm.json")
        self.assertEqual(evidence._confirmation(self.run, self.frozen, self.pin), slots)
        (schedules / "unregistered.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Unexpected continuation schedule"):
            evidence._confirmation(self.run, self.frozen, self.pin)

    def test_settled_startup_can_stop_between_two_identity_records(self):
        self.origin(self.run, self.inv)
        (self.run / "invocations" / f"{self.inv}.json").unlink()
        (self.run / "invocations" / ".writing-8r9p_ta0").write_bytes(b"")
        slots, rows = evidence.continued_rows(self.parent, self.run, self.pin, settled_invocation=self.inv)
        self.assertEqual(slots, self.screen)
        self.assertEqual(set(rows), set(self.remainder["attempted"]))
        for identity in (None, "c" * 32):
            with self.assertRaises(ValueError):
                evidence.continued_rows(self.parent, self.run, self.pin, settled_invocation=identity)
        (self.run / "blocks/0001").mkdir(parents=True)
        with self.assertRaises(ValueError):
            evidence.continued_rows(self.parent, self.run, self.pin, settled_invocation=self.inv)

    def test_source_invocation_must_be_the_single_recorded_origin(self):
        self.first_block()
        create(self.run / "invocations" / ("c" * 32 + ".json"), {"freeze_sha256": self.pin, "invocation": "c" * 32})
        with self.assertRaisesRegex(ValueError, "one recorded service"):
            evidence.continued_rows(self.parent, self.run, self.pin)

    def test_original_unsigned_journal_and_prepared_remainder_are_pinned(self):
        path = self.parent / "games" / self.screen[2]["id"] / "moves.jsonl"
        old = path.read_bytes()
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unsigned move journal"):
            evidence.baseline(self.parent, self.run, self.pin)
        path.write_bytes(old)
        remainder = self.run / "remainder.json"
        remainder.write_bytes(remainder.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            evidence.baseline(self.parent, self.run, self.pin)
