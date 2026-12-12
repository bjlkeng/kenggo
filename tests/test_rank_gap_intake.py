from hashlib import sha256
import json
import struct
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from kenggo import rank_gap_intake as intake
from kenggo.canonical_data import digest


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class RankGapIntakeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []
        self.payloads = []
        self.history = {
            "groups": {"held": "kgs-handle:held", "protected": "kgs-handle:protected"},
            "split": {"test_groups": ["kgs-handle:protected"], "validation_groups": ["kgs-handle:held"],
                      "train_before": "2025-09-01", "confirmation_from": "2025-11-01"},
            "blocked_ids": [], "blocked_sequences": [], "blocked_sgfs": [],
        }

    def game(self, *, white_stronger=False, pair=("6k", "7k"), dates="2025-03-04",
             black=None, white=None, action=None, result="B+R", archive_result="B+Res.",
             komi=6.5, overtime="5x30 byo-yomi", discovered=True, key="batch"):
        i = len(self.rows)
        black, white = black or f"black{i}", white or f"white{i}"
        br, wr = pair[::-1] if white_stronger else pair
        action = action or f";B[{chr(97 + i // 19)}{chr(97 + i % 19)}];W[ss]"
        member = f"games/{dates.replace('-', '/')}/game{i:03d}.sgf"
        data = (f"(;FF[4]GM[1]SZ[19]PB[{black}]PW[{white}]BR[{br}]WR[{wr}]"
                f"RU[Japanese]KM[{komi}]TM[1200]OT[{overtime}]DT[{dates}]RE[{result}]{action})").encode()
        row = {"url": "https://files.gokgs.com/" + member, "black": f"{black} [{br}]",
               "white": f"{white} [{wr}]", "type": "Ranked", "setup": "19×19", "page_key": key,
               "result": archive_result, "stage_discovered": discovered}
        self.rows.append(row)
        self.payloads.append((member, data))
        return row

    def bundle(self, name="archive"):
        path = self.root / (name + ".zip")
        with zipfile.ZipFile(path, "w") as z:
            for member, data in self.payloads:
                z.writestr(member, data)
        return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}

    def evaluate(self, name="intake", **kwargs):
        return intake.evaluate(self.rows, {"batch": self.bundle(name)}, self.history, self.root / name, **kwargs)

    def test_gate_requires_discovery_and_both_colors(self):
        for color in [False, False, False, True, True]:
            self.game(white_stronger=color)
        self.rows[4]["stage_discovered"] = False
        first = self.evaluate()
        self.assertEqual(first["accepted_games"], 5)
        self.assertEqual(first["gate_discovered_by_color"], {"B": 3, "W": 1})
        self.assertFalse(first["gate"])
        self.rows[4]["stage_discovered"] = True
        self.assertTrue(self.evaluate("second")["gate"])
        first_ref = self.root / "intake/accepted.jsonl"
        self.assertEqual(sha256(first_ref.read_bytes()).hexdigest(), first["sha256"]["accepted.jsonl"])
        with self.assertRaises(FileExistsError):
            intake.evaluate(self.rows, {}, self.history, self.root / "intake")

    def test_fresh_moves_value_masks_and_reserved_development_movers(self):
        self.game(result="W+T", archive_result="W+Time")
        self.game(result="?", archive_result="Unfinished")
        self.game()
        self.game(pair=("8k", "8k"), dates="2025-09-02", white="held")
        self.game(pair=("8k", "8k"), dates="2025-10-02")
        self.game(black="held")
        self.game(black="protected")
        self.game(dates="2025-11-01")
        for r in self.rows[-4:]:
            del r["result"]
        summary = self.evaluate()
        self.assertEqual((summary["accepted_games"], summary["eligible_moves"]), (4, 7))
        self.assertEqual(summary["by_role"]["validation_development"]["participant_groups"], 2)
        dev = summary["by_pair"]["8k-8k"]
        self.assertEqual((dev["accepted"], dev["eligible_moves"], dev["mover_groups"]), (1, 1, 1))
        accepted = lines(self.root / "intake/accepted.jsonl")
        self.assertEqual(accepted[3]["eligible_colors"], ["W"])
        self.assertEqual(accepted[3]["role"], "validation_development")
        for row, value in zip(accepted, (False, False, True, True)):
            record = row["record"]
            self.assertEqual(row["canonical_sha256"], digest(record))
            self.assertTrue(record["replay_validated"])
            self.assertEqual(record["recorded_value_supported"], value)
            self.assertFalse(record["duration_valid"])
            self.assertFalse(record["dynamic_clock_input_valid"])

    def test_bad_deflate_member_does_not_hide_the_other_game(self):
        first, second = self.game(), self.game()
        path = self.root / "partly-corrupt.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for member, data in self.payloads:
                archive.writestr(member, data)
        raw = bytearray(path.read_bytes())
        name_size, extra_size = struct.unpack_from("<HH", raw, 26)
        offset = 30 + name_size + extra_size
        raw[offset] |= 0b111  # Reserved DEFLATE block type in the first member.
        path.write_bytes(raw)
        ref = {"path": str(path), "sha256": sha256(raw).hexdigest()}
        out = self.root / "intake"
        result = intake.evaluate(self.rows, {"batch": ref}, self.history, out)
        self.assertEqual(result["accepted_games"], 1)
        decisions = {r["source_url"]: r for r in lines(out / "candidates.jsonl")}
        self.assertEqual(decisions[first["url"]]["reasons"], ["archive_read:invalid_compressed_member"])
        self.assertEqual(decisions[second["url"]]["status"], "accepted")

    def test_e1_legalities_sources_and_result_integrity(self):
        self.game(action=";B[aa];W[bb];B[aa]")
        self.game(komi=0.5)
        self.game(overtime="1x10 byo-yomi")
        self.game(result="W+R", archive_result="B+Res.")
        header_conflict = self.game()
        header_conflict["white"] = "changed [7k]"
        s = self.evaluate()
        self.assertEqual(s["accepted_games"], 0)
        reasons = s["reasons"]
        for key in ("invalid_or_unsupported_replay", "rules_or_komi_out_of_scope",
                    "metadata:time_control_unknown_or_out_of_scope", "conflicting_known_results",
                    "archive_sgf_header_mismatch_or_invalid"):
            self.assertIn(key, reasons)
        self.assertEqual(lines(self.root / "intake/candidates.jsonl")[1]["komi"], 0.5)

    def test_frozen_source_sgf_and_trajectory_exclusions(self):
        src = self.game()
        owner = self.game()
        third = self.game()
        self.history["blocked_ids"] = [src["url"]]
        self.history["blocked_sgfs"] = [sha256(self.payloads[1][1]).hexdigest()]
        self.history["blocked_sequences"] = [digest({"size": 19, "rules": "Japanese", "komi": 6.5,
                                                    "actions": [["B", 2 * 19], ["W", 360]]})]
        summary = self.evaluate()
        self.assertEqual(summary["accepted_games"], 0)
        rows = {q["source_url"]: q for q in lines(self.root / "intake/candidates.jsonl")}
        self.assertIn("previous_or_owner_excluded_source", rows[src["url"]]["reasons"])
        self.assertIn("previous_or_owner_excluded_sgf", rows[owner["url"]]["reasons"])
        self.assertIn("previous_canonical_trajectory", rows[third["url"]]["reasons"])

    def test_current_duplicates_and_contradictory_copies(self):
        for _ in range(2):
            self.game(black="sameblack", white="samewhite", action=";B[ca];W[ss]")
        for _ in range(2):
            self.game(action=";B[kf];W[ss]")
        summary = self.evaluate()
        self.assertEqual(summary["accepted_games"], 1)
        self.assertEqual(summary["reasons"]["duplicate_copy"], 1)
        self.assertEqual(summary["reasons"]["conflicting_duplicate_component"], 2)

    def test_color_and_partnership_limits(self):
        for _ in range(3):
            self.game(black="repeatb", white="repeatw")
        for _ in range(25):
            self.game()
        summary = self.evaluate()
        self.assertEqual(summary["by_pair"]["6k-7k"]["accepted_by_color"], {"B": 25, "W": 0})
        self.assertEqual(summary["reasons"], {"partnership_quota_filled": 1, "color_or_pair_quota_filled": 2})

    def test_followup_uses_alternate_zip_and_carries_partnerships_and_color_counts(self):
        row = self.game(black="repeatb", white="repeatw")
        row["archive_key"] = "opponent"
        prior = [{"status": "accepted", "pair": "6k-7k", "stronger_color": "B",
                  "groups": ["kgs-handle:repeatb", "kgs-handle:repeatw"]}] * 2
        prior += [{"status": "accepted", "pair": "7k-8k", "stronger_color": "W",
                   "groups": [f"old{i}", "oldwhite"]} for i in range(15)]
        self.game(white_stronger=True, pair=("7k", "8k"), key="opponent")
        self.game(key="opponent")
        result = intake.evaluate(self.rows, {"opponent": self.bundle()}, self.history,
                                 self.root / "new", carried=prior)
        self.assertEqual(result["accepted_games"], 1)
        self.assertEqual(result["reasons"], {"partnership_quota_filled": 1, "color_or_pair_quota_filled": 1})
        self.assertNotEqual(intake._candidate_evidence(row)[1], intake._candidate_evidence(
            {k: v for k, v in row.items() if k != "archive_key"})[1])

    def test_followup_rejects_an_original_already_seen_under_another_url(self):
        self.game(black="first", white="second", action=";B[cd];W[dc]")
        self.assertEqual(self.evaluate()["accepted_games"], 1)
        past = lines(self.root / "intake/candidates.jsonl")
        other = self.game(black="first", white="second", action=";B[cd];W[dc]")
        self.assertNotEqual(other["url"], past[0]["source_url"])
        result = intake.evaluate([other], {"batch": self.bundle()}, self.history, self.root / "later", carried=past)
        self.assertEqual(result["accepted_games"], 0)
        self.assertEqual(result["reasons"], {"duplicate_of_pilot_record": 1})

    def test_followup_verifier_matches_the_saved_application_property_and_archive_fields(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"tools"), *sys.path]):
            from verify_rank_gap_followup import verify_original_games
        row = self.game()
        row.update(archive_key="opponent", viewable="Yes", bundle_url="https://www.gokgs.com/servlet/archives/test.zip")
        member, data = self.payloads[0]
        self.payloads[0] = member, data.replace(b"FF[4]", b"FF[4]AP[CGoban:3]")
        bundles = {"opponent": self.bundle()}
        summary = intake.evaluate([row], bundles, self.history, self.root/"wave")
        self.assertEqual(summary["accepted_games"], 1)
        decisions = lines(self.root/"wave/candidates.jsonl")
        saved = lines(self.root/"wave/accepted.jsonl")
        self.assertEqual(saved[0]["record"]["metadata"]["AP"], ["CGoban", "3"])
        self.assertNotIn("stage_discovered", saved[0]["record"]["archive"])
        verify_original_games([row], decisions, saved, self.history, bundles)
        saved[0]["record"]["archive"]["start"] = "changed after replay"
        saved[0]["canonical_sha256"] = digest(saved[0]["record"])
        with self.assertRaisesRegex(ValueError, "differs from its canonical"):
            verify_original_games([row], decisions, saved, self.history, bundles)

    def test_expansion_retains_pilot_and_frozen_missing_slot(self):
        for color in (False, True, False, True, False):
            self.game(white_stronger=color)
        self.game(key="absent")
        self.assertTrue(self.evaluate()["gate"])
        self.game()
        ref = self.bundle("later")
        expanded = intake.evaluate(self.rows, {"batch": ref, "absent": ref}, self.history, self.root / "later",
                                   previous=self.root / "intake")
        self.assertEqual(expanded["accepted_games"], 6)
        self.assertEqual(expanded["reasons"], {"no_verified_archive": 1})
        self.assertEqual(lines(self.root / "intake/accepted.jsonl"), lines(self.root / "later/accepted.jsonl")[:5])
        self.rows[0]["result"] = "W+T"
        with self.assertRaisesRegex(ValueError, "result evidence changed"):
            intake.evaluate(self.rows, {}, self.history, self.root / "changed", previous=self.root / "intake")

    def test_bad_bundle_pin_and_result_evidence_binding(self):
        row = self.game()
        self.history["archive_results"] = {row["url"]: row.pop("result")}
        ref = self.bundle()
        ref["sha256"] = "0" * 64
        result = intake.evaluate(self.rows, {"batch": ref}, self.history, self.root / "corrupt")
        self.assertEqual(result["reasons"], {"archive_read:archive_pin_mismatch": 1})
        self.assertEqual(self.evaluate()["accepted_games"], 1)
