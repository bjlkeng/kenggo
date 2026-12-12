from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from kenggo import rank_gap_followup as follow
from kenggo.cached_coverage_audit import file_hash


class FollowupTest(unittest.TestCase):
    def setUp(self):
        self.history = {"blocked_ids": [], "groups": {}, "excluded_account_months": [],
                        "split": {"test_groups": ["kgs-handle:sealed"], "validation_groups": ["kgs-handle:held"],
                                  "train_before": "2025-09-01", "confirmation_from": "2025-11-01"}}

    @staticmethod
    def listing(i, *, black="alice [6k]", white="bob [7k]"):
        return {"url": f"https://files.gokgs.com/games/2025/1/5/game{i}.sgf", "black": black,
                "white": white, "page_key": "alice-2025-01", "type": "Ranked", "start": "1/5/25 8:00 PM",
                "setup": "19×19", "viewable": "Yes", "result": "B+Res.",
                "bundle_url": "https://www.gokgs.com/servlet/archives/en_US/alice-all-2025-1.zip"}

    def test_only_uninspected_urls_and_open_training_colors_enter_the_freeze(self):
        first, missing, old, protected, filled = (self.listing(n) for n in range(5))
        old["result"] = "W+Time"
        protected["white"] = "held [7k]"
        filled.update(black="bob [8k]", white="carol [7k]")
        prior = [{"source_url": missing["url"], "status": "rejected", "reasons": ["no_verified_archive"]},
                 {"source_url": old["url"], "status": "rejected", "reasons": ["rules_or_komi_out_of_scope"]}]
        prior.extend({"source_url": f"prior/{n}", "status":"accepted", "reasons":[],
                      "pair":"7k-8k", "stronger_color":"W"} for n in range(15))
        rows = [first, missing, old, protected, filled]
        selected = follow.candidates(rows, self.history, prior, {})
        self.assertEqual({r["url"] for r in selected}, {first["url"], missing["url"]})
        self.assertTrue(all("result" not in r for r in selected))
        self.assertEqual(follow.candidates([{**r, "result":"?"} for r in rows[::-1]], self.history, prior, {}), selected)
        blocked = follow.history_for_intake(self.history, prior)["blocked_ids"]
        self.assertIn(old["url"], blocked)
        self.assertNotIn(missing["url"], blocked)

    def test_verified_alternate_member_preserves_listing_identity(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "other.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("games/2025/1/5/game0.sgf", b"original")
            ref = {"path":str(path), "sha256":file_hash(path)}
            rows = [self.listing(0), self.listing(1)]
            chosen = follow.candidates(rows, self.history, [], {"bob-2025-01": ref})
            by_id = {r["url"]:r for r in chosen}
            self.assertEqual(by_id[rows[0]["url"]]["archive_key"], "bob-2025-01")
            self.assertEqual(by_id[rows[0]["url"]]["page_key"], "alice-2025-01")
            self.assertEqual(by_id[rows[1]["url"]]["archive_key"], "alice-2025-01")
            with self.assertRaises(ValueError):
                follow.candidates(rows, self.history, [], {"bob-2025-01":{**ref, "sha256":"0"*64}})

    def test_page_plan_uses_training_headers_and_skips_reserved_and_previously_read_pages(self):
        meta = {"PB":"alice", "PW":"bob", "BR":"6k", "WR":"7k", "KM":6.5, "DT":"2025-02-03"}
        self.history["excluded_account_months"] = ["alice-2025-01"]
        old_plan = {"config": {}, "pages":{"pilot":[{"key":"bob-2025-01"}]}}
        with patch.object(follow, "read", return_value={}), patch.object(
                follow, "training_headers", return_value=[meta, {**meta,"PB":"sealed","PW":"held"}]):
            pages = follow.page_plan(self.history, [], [], old_plan)
        keys = [p["key"] for p in pages]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), {f"{h}-2025-{m:02d}" for h in ("bob","alice") for m in range(2,9)})


if __name__ == "__main__":
    unittest.main()
