from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fine_openings as deck
from kenggo.examples import read_shards
from kenggo.go import Game, PASS
from kyu_joint_schedule import IDENTITIES, ROOT, digest
from kyu_selfplay_openings import SCOPES, dihedral_key


def observations(source, moves, scope=SCOPES[0]):
    game, rows = Game.new(), []
    for ply in range(len(moves) + 1):
        rows.append({"source_url": source, "row_key": digest([source, ply]), "ply": ply,
                     "sgf_sha256": digest(["sgf", source]), "canonical_sha256": digest(["game", source]),
                     "mover": game.position.to_play, "state_sha256": game.snapshot,
                     "role": scope.removesuffix("_komi13"), "komi_halfpoints": 13})
        if ply < len(moves):
            game = game.play(game.position.to_play, int(moves[ply]))
    return rows


def streams():
    return {scope: [{"cohort": scope, **{k: digest([scope, k, i]) for k in IDENTITIES}}
                    for i in range(74)] for scope in SCOPES}


class FineOpeningTests(unittest.TestCase):
    def assert_balanced(self, rows):
        self.assertEqual([row["opening"] for row in rows], list(range(1, 149)))
        self.assertEqual([row["stage"] for row in rows], ["screen"] * 16 + ["refine"] * 32 + ["confirm"] * 100)
        self.assertEqual([row["cohort"] for row in rows], list(SCOPES) * 74)
        for key in IDENTITIES:
            self.assertEqual(len({row[key] for row in rows}), 148)

    def test_replay_binds_ninth_position_full_history_and_symmetry(self):
        moves = np.array([72, 288, 60, 300, 294, 111, 249, 309])
        rows = observations("one", moves)
        opening = deck._opening(SCOPES[0], rows, moves)
        self.assertEqual(opening["actions"], moves.tolist())
        self.assertEqual(opening["snapshot"], rows[-1]["state_sha256"])
        rotated = 360 - moves
        other = deck._opening(SCOPES[1], observations("two", rotated, SCOPES[1]), rotated)
        self.assertEqual(opening["d4_sha256"], other["d4_sha256"])
        self.assertNotEqual(opening["snapshot"], other["snapshot"])
        for key, value in (("role", "population_confirmation"), ("komi_halfpoints", 1), ("source_url", "new"),
                           ("row_key", "bad"), ("state_sha256", "bad"), ("mover", "W"),
                           ("canonical_sha256", "bad"), ("sgf_sha256", "bad")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                deck._opening(SCOPES[0], [*rows[:-1], {**rows[-1], key: value}], moves)
        with self.assertRaises(ValueError):
            deck._opening(SCOPES[0], rows, np.repeat(moves[0], 8))
        self.assertIsNone(deck._opening(SCOPES[0], rows, np.array([PASS, *moves[1:]])))

    def test_short_evaluation_game_cannot_take_the_next_games_moves(self):
        moves = np.arange(8)
        rows = observations("short", [], SCOPES[1]) + observations("complete", moves, SCOPES[1])
        manifest = {"rows": rows, "source_ids": ["short", "complete"], "role": "validation_development",
                    "purpose": "epoch_validation", "arrays": {"path": "labels", "sha256": "pin"}}
        labels = BytesIO()
        np.savez(labels, action=np.array([15, *moves, 9]))
        labels.seek(0)
        with patch.object(deck, "_read", return_value=manifest), patch.object(deck, "_checked", return_value=labels):
            (complete,), short = deck._evaluation({}, SCOPES[1], "epoch_validation")
        self.assertEqual(short, 1)
        self.assertEqual(complete["actions"], moves.tolist())
        self.assertEqual(complete["source_id_sha256"], digest("complete"))

    def test_cannot_read_another_role_even_if_the_shard_is_listed(self):
        role = "population_development"
        examples = {"config": {"shard_size": 256}, "artifacts": {role: [
            {"rows": 10, "metadata": "other/00000.parquet", "arrays": "other/00000.npz"}]}}
        members = [{"role": role, "policy_actions": 10, "actions": 10, "source_url": "game", "exclusions": []}]
        with patch.object(deck, "_checked") as check, self.assertRaisesRegex(ValueError, "role-specific"):
            next(deck._candidates(SCOPES[0], members, examples, 0, ROOT, set()))
        check.assert_not_called()

    def test_rejects_all_kinds_of_repeat_across_prior_games_stages_and_cohorts(self):
        pool = streams()
        prior = {k: digest(k) for k in IDENTITIES}
        first, second = (pool[s] for s in SCOPES)
        second[24:24] = [{**second[24], key: first[0][key]} for key in IDENTITIES]
        first[:0] = [{**first[0], key: prior[key]} for key in IDENTITIES]
        dealt = deck._deal({scope: iter(v) for scope, v in pool.items()}, [prior])
        self.assert_balanced(dealt)
        self.assertEqual(dealt, deck._deal({s: iter(v) for s, v in streams().items()}, []))
        with self.assertRaisesRegex(ValueError, "Too few unused"):
            deck._deal({s: iter(v) for s, v in streams().items()}, [dealt[-1]])

    def check_local_deck(self):
        """Use python tests/test_fine_openings.py FineOpeningTests.check_local_deck with local E2/E4 data."""
        result = deck.build_deck()
        rows = result["openings"]
        self.assert_balanced(rows)
        self.assertEqual(result["deck_sha256"], digest(rows))
        self.assertEqual(result["deck_sha256"], "33125678e2da66e10805dfa324e230e47f2e8d67790290fe66458ee360156a82")
        self.assertEqual(result["opening_audit"]["prior_overlap"], 0)
        for key in ("scratch_light_design", "original_deck", "joint_deck"):
            previous = deck._read(result["sources"][key])["openings"]
            for identity in IDENTITIES:
                self.assertTrue({r[identity] for r in rows}.isdisjoint(r[identity] for r in previous))

        # Scan the original role files independently of the dealer's per-game shard offsets.
        ref = result["sources"]["examples_manifest"]
        selected = {row["source_id_sha256"]: row for row in rows}
        verified = Counter()
        for scope in SCOPES:
            role = scope.removesuffix("_komi13")
            for arrays, records in read_shards((ROOT / ref["path"]).parent, ref["sha256"], role):
                for i, record in enumerate(records):
                    if record["ply"] > 8:
                        continue
                    key = digest(record["source_url"])
                    if key not in selected:
                        continue
                    row = selected[key]
                    self.assertEqual(row["cohort"], scope)
                    self.assertEqual(record["canonical_sha256"], row["canonical_sha256"])
                    self.assertEqual(record["sgf_sha256"], row["sgf_sha256"])
                    self.assertEqual(record["ply"], verified[key])
                    if record["ply"] == 8:
                        self.assertEqual(record["state_sha256"], row["snapshot"])
                        self.assertEqual(row["d4_sha256"], digest(dihedral_key(row["actions"])))
                    else:
                        self.assertEqual(arrays["action"][i], row["actions"][record["ply"]])
                    verified[key] += 1
        self.assertEqual(verified, dict.fromkeys(selected, 9))


if __name__ == "__main__":
    unittest.main()
