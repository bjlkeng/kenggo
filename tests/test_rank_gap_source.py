import importlib.util
from pathlib import Path
import tempfile
import unittest

from kenggo import cached_coverage_audit as cached, rank_gap_source as source


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect_rank_gaps", ROOT / "tools/collect_rank_gaps.py")
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def row(page="alice-2025-01", **updates):
    return {"white": "Bob [7k]", "black": "Alice [6k]", "type":"Ranked", "setup":"19×19",
            "url":"https://files.gokgs.com/games/2025/1/4/Bob-Alice.sgf", "result":"W+Res.",
            "start":"1/4/25", "viewable":"Yes", "page_key":page,
            "bundle_url":"https://www.gokgs.com/servlet/archives/en_US/Alice-all-2025-1.zip", **updates}


class RankGapSourceTests(unittest.TestCase):
    def setUp(self):
        self.history = {"blocked_ids":[], "groups":{}, "split":{"train_before":"2025-09-01",
                        "confirmation_from":"2025-11-01", "test_groups":[], "validation_groups":[]}}

    def test_blind_freeze_prefers_cached_copy_and_marks_new_discovery(self):
        old, new = row(), row("bob-2025-01", result="W+R")
        selected = source.candidate_rows([old], [new], self.history, {"alice-2025-01":{}})
        self.assertEqual(len(selected), 1)
        self.assertTrue(selected[0]["stage_discovered"])
        self.assertNotIn("result", selected[0])
        self.assertEqual(selected[0]["page_key"], old["page_key"])
        self.assertEqual(collector.bind_results(selected,[old,new]), [{**selected[0],"result":"W+Res."}])
        self.assertFalse(source.candidate_rows([old], [], self.history, {"alice-2025-01":{}})[0]["stage_discovered"])
        self.assertEqual(source.candidate_rows([old],[new], self.history, {}, [old["url"]]), [])

    def test_prior_games_bots_and_reserved_training_accounts_are_excluded(self):
        record = row()
        self.history["blocked_ids"] = [record["url"]]
        self.assertEqual(source.candidate_rows([], [record], self.history, {}), [])
        self.history["blocked_ids"] = []
        self.history["split"]["validation_groups"] = ["kgs-handle:alice"]
        self.assertEqual(source.candidate_rows([], [record], self.history, {}), [])
        self.history["split"]["validation_groups"] = []
        self.assertEqual(source.candidate_rows([], [row(black="FooBot [6k]")], self.history, {}), [])

    def test_development_requires_same_rank_and_reserved_account(self):
        record = row(black="Alice [8k]",white="Bob [8k]",url="https://files.gokgs.com/games/2025/9/4/Bob-Alice.sgf")
        self.assertEqual(source.candidate_rows([], [record], self.history, {}), [])
        self.history["split"]["validation_groups"] = ["kgs-handle:bob"]
        self.assertEqual(len(source.candidate_rows([], [record], self.history, {})),1)

    def test_budget_and_conditional_unlock(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            summary = run / "summary.json"
            cached.save_json(summary, {"gate":True,"gate_discovered_by_color":{"B":1,"W":9}})
            cached.save_json(run / "pilot-analysis.json", {"summary":cached.ref(summary)})
            with self.assertRaisesRegex(ValueError, "did not qualify"):
                collector.pilot_summary(run)
        self.assertEqual(sum(source.ALLOCATION.values()), 200)
        targets = collector.starting_targets(collector.load(collector.CONFIG))
        self.assertEqual(sum(targets.values()),180)
        self.assertEqual(targets["6k-7k","B"],25)


if __name__ == "__main__":
    unittest.main()
