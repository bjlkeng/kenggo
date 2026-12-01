import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kenggo import history16_review as review
from kenggo.continuation_data import reference
from kenggo.go import Game, PASS
from kenggo.match_sgf import export_match_sgf
from kenggo.rules_replay import dump_game
import test_human_rank_matches as fixtures


class History16ReviewTests(unittest.TestCase):
    def game(self):
        game = Game.new(candidate_color="B")
        for color, action in (("B", 1), ("W", 0), ("B", 19), ("W", 360), ("B", PASS), ("W", PASS)):
            game = game.play(color, action)
        record = {"state": json.loads(dump_game(game)), "slot": {"candidate_color": "B"},
                  "snapshot": game.snapshot, "actual_actions": len(game.moves)}
        return game, record

    def test_replay_keeps_captures_passes_and_board_orientation(self):
        game, record = self.game()
        moves, frames = review.board_frames(record, export_match_sgf(game))
        self.assertEqual(moves, [[m.color, m.action] for m in game.moves])
        self.assertIn([0, "."], frames[2])
        self.assertEqual(frames[-2:], [[], []])
        board = ["."] * 361
        for frame, position in zip(frames, game.positions[1:]):
            for point, value in frame:
                board[point] = value
            self.assertEqual(tuple(board), position.board)

    def test_changed_actions_and_snapshot_are_rejected(self):
        game, record = self.game()
        with self.assertRaisesRegex(ValueError, "SGF actions"):
            review.board_frames(record, export_match_sgf(game).replace(b"B[ba]", b"B[bb]"))
        record["snapshot"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "snapshot"):
            review.board_frames(record, export_match_sgf(game))

    def test_examples_follow_schedule_and_do_not_use_unverified_outcomes(self):
        games = [{"id": "first", "verified": False, "result": "W"},
                 {"id": "second", "verified": True, "result": "L"},
                 {"id": "third", "verified": True, "result": "L"},
                 {"id": "fourth", "verified": True, "result": "U"}]
        self.assertEqual(review.first_examples(games), {"W": None, "L": "second", "U": "fourth"})

    def rank_fixture(self):
        fixture = fixtures.HumanRankMatchesTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        return fixture

    def test_native_verified_rank_is_published_and_changed_record_fails(self):
        fixture = self.rank_fixture()
        fixture.synthetic()
        ref = reference(fixture.root / "result/summary.json")
        data = review.rank_readout(ref)
        self.assertEqual(len(data["games"]), 4)
        self.assertTrue(all(g["verified"] for g in data["games"]))
        self.assertEqual(data["statistics"]["counts"]["N"], 4)
        record = Path(data["evidence"][0]["record"]["path"])
        record.write_text(record.read_text() + " ")
        with self.assertRaises(ValueError):
            review.rank_readout(ref)

    def test_unverified_and_missing_games_keep_frozen_denominator(self):
        fixture = self.rank_fixture()
        with patch.object(fixtures.worker, "read_records", side_effect=ValueError("native check failed")):
            fixture.synthetic()
        data = review.rank_readout(reference(fixture.root / "result/summary.json"))
        self.assertEqual(data["statistics"]["counts"]["U"], 4)
        self.assertEqual(len(data["games"]), 4)
        self.assertTrue(all(not g["verified"] and g["result"] == "U" for g in data["games"]))
        self.assertEqual(data["examples"], {"W": None, "L": None, "U": None})

    def test_changed_saved_statistics_are_rejected(self):
        fixture = self.rank_fixture()
        fixture.synthetic()
        ref = reference(fixture.root / "result/summary.json")
        original = review.summarize
        def changed(*args, **kwargs):
            result = copy.deepcopy(original(*args, **kwargs))
            next(iter(result["arms"].values()))["counts"]["N"] += 1
            return result
        with patch.object(review, "summarize", side_effect=changed), self.assertRaisesRegex(ValueError, "statistics"):
            review.rank_readout(ref)

    def test_compact_presentation_preserves_source_counts_and_missing_examples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = {"bundle_id": "fixture", "training": {}, "evaluations": {},
                "ranks": {"1k": {"examples": {"W": None, "L": "b", "U": "a"},
                    "statistics": {"counts": {"N": 3, "W": 0, "L": 2, "U": 1}},
                    "games": [{"id": "a"}, {"id": "b"}, {"id": "c"}], "evidence": []}}, "probe": {}}
            original = root / "original.html"
            original.write_text('<script id="expanded-data" type="application/json">' + json.dumps(data) + '</script>')
            ref = reference(original)
            original.with_suffix(".manifest.json").write_text(json.dumps({"page": ref}))
            with patch.object(review, "HISTORY", None):
                output = review.refresh(ref, root / "compact.html", compact=True)
                compact, page = review.read_review(output)
                self.assertEqual(compact["ranks"]["1k"]["statistics"], data["ranks"]["1k"]["statistics"])
                self.assertEqual(compact["ranks"]["1k"]["games"], [{"id": "a"}, {"id": "b"}])
                self.assertIsNone(compact["ranks"]["1k"]["examples"]["W"])
                self.assertNotIn("<body", page)
                self.assertEqual(reference(original), ref)
                with self.assertRaisesRegex(ValueError, "unused"):
                    review.refresh(ref, root / "compact.html", compact=True)


if __name__ == "__main__":
    unittest.main()
