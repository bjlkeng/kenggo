from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

from kenggo.canonical_data import digest
from kenggo.checkpoints import json_hash, save_json
from kenggo.go import Game, PASS, opponent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kyu_cross_rank_schedule as schedule


class CrossRankScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(20261206)
        rows = []
        for n in range(1, 65):
            game = Game.new()
            actions = rng.sample(range(PASS), 8)
            for action in actions:
                game = game.play(game.position.to_play, action)
            rows.append({"opening": n, "cohort": schedule.SCOPES[(n-1) % 2], "actions": actions,
                         "d4_sha256": digest(schedule.dihedral_key(actions)), "snapshot": game.snapshot,
                         "source_id_sha256": digest(["source", n]), "sgf_sha256": digest(["sgf", n]),
                         "canonical_sha256": digest(["game", n])})
        cls.deck = {"schema": "kyu_selfplay_openings_v1", "plies": 8, "selected": 64,
                    "deck_sha256": digest(rows), "openings": rows}
        cls.selected = {f"{i}k": ("three" if i % 2 else "greedy") for i in range(1, 13)}
        cls.slots = schedule.build_slots(rows, cls.selected)

    def test_balanced_panels_share_seeds_openings_and_original_colors(self):
        slots = self.slots
        counts = Counter(r["panel"] for r in slots)
        self.assertEqual(counts, {"rank_only": 1648, "rank_and_search": 864})
        self.assertEqual(len({r["id"] for r in slots}), 2512)
        seen_seeds, role_seeds, blocks = {}, {}, defaultdict(list)
        for r in slots:
            edge, number, color = r["edge"], r["opening"], r["stronger_color"]
            self.assertRegex(r["id"], r"^[a-zA-Z0-9_-]+$")
            self.assertEqual(r["ranks"], {color: r["stronger"], opponent(color): r["weaker"]})
            self.assertEqual(r["cohort"], self.deck["openings"][number - 1]["cohort"])
            self.assertEqual(r["opening_actions"], self.deck["openings"][number - 1]["actions"])
            self.assertEqual(r["opening_sha256"], self.deck["openings"][number - 1]["d4_sha256"])
            blocks[r["panel"], edge, number].append(color)
            for side, rank in r["ranks"].items():
                self.assertEqual(r["arms"][side], "raw" if r["panel"] == "rank_only" else self.selected[rank])
                key = (edge, number, color, side)
                seed = r["seeds"][side]
                self.assertEqual(seen_seeds.setdefault(seed, key), key)
                self.assertEqual(role_seeds.setdefault(key, seed), seed)
                encoded = json.dumps([schedule.SEED_DOMAIN, edge, number, color, side, rank],
                                     separators=(",", ":")).encode()
                self.assertEqual(seed, int.from_bytes(sha256(encoded).digest()[:4], "big"))
        self.assertEqual(len(role_seeds), 1648 * 2)
        self.assertTrue(all(sorted(colors) == ["B", "W"] for colors in blocks.values()))
        for panel, adjacent, wider in (("rank_only", 64, 24), ("rank_and_search", 32, 16)):
            for edges, pairs in ((schedule.NEIGHBORS, adjacent), (schedule.ANCHORS, wider)):
                for w, s in edges:
                    self.assertEqual({n for p, e, n in blocks if (p, e) == (panel, f"{w}-{s}")},
                                     set(range(1, pairs + 1)))
        prefix = Counter((r["panel"], r["edge"]) for r in slots[:128])
        self.assertEqual(len(prefix), 32)
        self.assertEqual(set(prefix.values()), {4})
        self.assertEqual({r["opening"] for r in slots[:128]}, {1, 2})
        self.assertEqual(min(r["opening"] for r in slots[128:]), 3)

    def test_replays_openings_and_rejects_repeated_origins_and_changed_snapshot(self):
        self.assertEqual(schedule.validate_openings(self.deck, self.deck["deck_sha256"]), self.deck["openings"])
        for key, replacement in (("source_id_sha256", self.deck["openings"][0]["source_id_sha256"]),
                                 ("snapshot", "0" * 64), ("d4_sha256", "0" * 64),
                                 ("cohort", self.deck["openings"][0]["cohort"])):
            other = deepcopy(self.deck)
            other["openings"][1][key] = replacement
            other["deck_sha256"] = digest(other["openings"])
            with self.subTest(key=key), self.assertRaises(ValueError):
                schedule.validate_openings(other, other["deck_sha256"])
        changed = deepcopy(self.deck)
        changed["openings"][0]["actions"][0] = PASS
        with self.assertRaises(ValueError):
            schedule.validate_openings(changed, self.deck["deck_sha256"])

    def test_exclusive_freeze_recovers_a_matching_orphan_and_rejects_changed_slots(self):
        settings = {"selected_rules": self.selected}
        source = ("1" * 40, "2" * 40)
        with tempfile.TemporaryDirectory() as tmp, patch.object(schedule, "_inputs", return_value=(settings, self.deck["openings"])), \
                patch.object(schedule, "_source", return_value=source):
            run = Path(tmp)
            raw = schedule._schedule(self.deck["openings"], settings, *source)
            save_json(run / "schedule.json", raw)
            pin = schedule.write_freeze(run)
            frozen, slots = schedule.load_schedule(run, pin)
            self.assertEqual(slots, self.slots)
            self.assertEqual(frozen["source_commit"], source[0])
            self.assertEqual(frozen["schedule"]["sha256"], json_hash(raw))
            self.assertEqual(frozen["cost_checkpoint_slots"], 128)
            self.assertEqual(frozen["statistics"]["bootstrap_seed"], 2026120608)
            with self.assertRaises(FileExistsError):
                schedule.write_freeze(run)
            raw["slots"][0]["seeds"]["B"] += 1
            altered = save_json(run / "schedule.json", raw, replace=True)
            with self.assertRaises(ValueError):
                schedule.load_schedule(run, pin)
            frozen["schedule"]["sha256"] = altered
            fake_pin = save_json(run / "freeze.json", frozen, replace=True)
            with self.assertRaises(ValueError):
                schedule.load_schedule(run, fake_pin)
            (run/"freeze.json").unlink()
            with self.assertRaises(ValueError):
                schedule.write_freeze(run)
            self.assertFalse((run/"freeze.json").exists())


if __name__ == "__main__":
    unittest.main()
