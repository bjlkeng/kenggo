from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import scratch_light_design as design
from kenggo.go import Game, opponent
from kyu_joint_schedule import CONFIG, IDENTITIES, digest, read, recipe
from kyu_joint_statistics import CELLS, COLORS, RANKS, target_score


def opening(i, scope):
    return {"cohort": scope, "actions": list(range(8)), "snapshot": digest(i),
            **{k: digest([k, i]) for k in IDENTITIES}}


def inputs():
    config = read(CONFIG)
    incumbent = {rank: recipe("direct_light", rank, config, {}) for rank in RANKS}
    rows = [opening(i, design.SCOPES[i % 2]) for i in range(140)]
    return {"seed_domain": design.SEED_DOMAIN, "openings": design._deal(rows, [], []),
            "recipes": design._recipes(incumbent)}


def brute_force(ranks, arms, losses):
    options = []
    for path in product(arms, repeat=len(ranks)):
        nodes = [("sl", rank, arm, None) for rank, arm in zip(ranks, path, strict=True)]
        edges = [("self", f"{a}-{b}", strong, weak)
                 for a, b, weak, strong in zip(ranks[:-1], ranks[1:], path[:-1], path[1:], strict=True)]
        if any(key not in losses for key in nodes + edges):
            continue
        sl = sum(losses[k] for k in nodes) / len(nodes)
        adjacent = sum(losses[k] for k in edges) / len(edges)
        options.append((max(sl, adjacent), (sl + adjacent) / 2, sum(a != "incumbent" for a in path),
                        tuple(arms.index(a) for a in path), path))
    return dict(zip(ranks, min(options)[-1], strict=True)) if options else None


class ScratchLightDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = inputs()
        cls.screen = design.screen_slots(cls.design)

    def test_replay_binds_all_eight_moves_and_the_following_exposed_position(self):
        scope = design.SCOPES[0]
        game = Game.new()
        rows, actions = [], np.array([5, 268, 2, 200, 62, 103, 217, 311, 71])
        for ply, action in enumerate(actions):
            rows.append({"source_url": "exposed-source", "role": "population_development", "komi_halfpoints": 13,
                         "canonical_sha256": "game", "sgf_sha256": "sgf", "row_key": digest(["exposed-source", ply]),
                         "ply": ply, "state_sha256": game.snapshot, "mover": game.position.to_play})
            if ply < 8:
                game = game.play(game.position.to_play, int(action))
        manifest = {"purpose": "assessment", "role": "population_development", "version": "history_diagnostic_v1",
                    "fixture_only": False, "rows": rows}
        result, = design._assessment_openings(manifest, actions, scope)
        self.assertEqual(result["actions"], list(actions[:8]))
        self.assertEqual(result["snapshot"], game.snapshot)
        for field in ("state_sha256", "sgf_sha256", "row_key"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = [*rows[:-1], {**rows[-1], field: "different"}]
                design._assessment_openings({**manifest, "rows": changed}, actions, scope)
        with self.assertRaises(ValueError):
            design._assessment_openings({**manifest, "role": "validation_confirmation"}, actions, scope)

    def test_deck_deduplicates_each_identity_balances_both_stages_and_reproduces(self):
        rows = [opening(i, design.SCOPES[i % 2]) for i in range(150)]
        old = [{**r, "opening": i} for i, r in enumerate(rows[:8])]
        rows[10] = dict(rows[0])
        for i, key in enumerate(IDENTITIES[1:], start=1):
            rows[10 + i][key] = old[i][key]
        deck = design._deal(rows, old, old)
        self.assertEqual(design._deal(list(reversed(rows)), old, old), deck)
        for key in IDENTITIES:
            self.assertEqual(len({r[key] for r in deck}), 116)
            self.assertTrue({r[key] for r in deck}.isdisjoint(r[key] for r in old))
        for stage, n in design.PAIRS.items():
            self.assertEqual(Counter(r["cohort"] for r in deck if r["stage"] == stage),
                             {scope: n // 2 for scope in design.SCOPES})
        with self.assertRaisesRegex(ValueError, "Historical opening"):
            design._deal(rows, [{**old[1], "actions": list(reversed(range(8)))}], old)

    def test_every_choice_and_color_uses_the_matched_players_and_panel_start(self):
        ladder = {rank: design.ARMS[i % 5] for i, rank in enumerate(RANKS)}
        confirmed = design.confirm_slots(self.design, ladder)
        self.assertEqual((len(self.screen), len(confirmed)), (10720, 9200))
        self.assertEqual(design.confirm_slots(self.design, None), [])
        with self.assertRaises(ValueError):
            design.confirm_slots(self.design, {"12k": "top"})
        player_trials = {}
        cells = Counter()
        for slot in self.screen + confirmed:
            panel, edge, color, stage = (slot[k] for k in ("panel", "edge", "stronger_color", "stage"))
            strong, weak = slot["strong_arm"], slot["weak_arm"]
            if stage == "confirm":
                expected = dict.fromkeys(RANKS, "incumbent") if slot["method"] == "incumbent" else ladder
                self.assertEqual((strong, weak), (expected[slot["stronger"]], None if panel == "sl" else expected[slot["weaker"]]))
            cells[stage, panel, edge, strong, weak, slot["method"], color] += 1
            for side in COLORS:
                trial = (stage, panel, edge, slot["opening"], color, side)
                self.assertEqual(player_trials.setdefault(trial, slot["seeds"][side]), slot["seeds"][side])
            self.assertEqual(slot["recipes"][color], self.design["recipes"][slot["stronger"]][strong])
            if panel == "sl":
                self.assertEqual(slot["opening_actions"], [])
                self.assertEqual(slot["arms"][opponent(color)], "human")
                self.assertIsNone(slot["recipes"][opponent(color)])
                self.assertIsNone(weak)
            else:
                self.assertEqual(slot["opening_actions"], self.design["openings"][slot["opening"]-1]["actions"])
                self.assertEqual(slot["recipes"][opponent(color)], self.design["recipes"][slot["weaker"]][weak])
        self.assertEqual(len(set(player_trials.values())), len(player_trials))
        self.assertEqual(len({s["id"] for s in self.screen + confirmed}), 19920)
        for panel, edge in CELLS:
            for strong, weak, color in product(design.ARMS, (None,) if panel == "sl" else design.ARMS, COLORS):
                method = strong if weak is None else f"{weak}_{strong}"
                self.assertEqual(cells["screen", panel, edge, strong, weak, method, color], 16)
        self.assertEqual({count for key, count in cells.items() if key[0] == "confirm"}, {100})

    def test_only_eligible_cells_with_all_scheduled_denominators_can_select(self):
        results = {s["id"]: {"outcome": "D", "verified": True, "reason": "fixture"} for s in self.screen}
        altered = [s for s in self.screen if s["panel"] == "sl" and s["edge"] == "12k" and s["strong_arm"] == "incumbent"]
        results[altered[0]["id"]] = {"outcome": "U", "verified": False, "reason": "missing_receipt"}
        results[altered[1]["id"]] = {"outcome": "W", "verified": False, "reason": "bad_signature"}
        lock = design.select(self.design, self.screen, results)
        self.assertEqual(lock["ladder"], {r: "soft" if r == "12k" else "incumbent" for r in RANKS})
        self.assertEqual(len(lock["cells"]), 335)
        changed = lock["cells"][0]
        self.assertEqual(changed["counts"], {"W": 0, "L": 0, "D": 30, "U": 2, "N": 32, "verified": 30})
        self.assertEqual(changed["score_bounds"], [15/32, 17/32])
        self.assertEqual(changed["quality_failures"], ["over_5_percent_unverified"])
        self.assertEqual(changed["unresolved_reasons"], {"bad_signature": 1, "missing_receipt": 1})
        self.assertEqual({c["target"] for c in lock["cells"] if c["panel"] == "self"},
                         {target_score("self", edge) for panel, edge in CELLS if panel == "self"})
        results.pop(altered[0]["id"])
        partial = design.select(self.design, self.screen, results)
        self.assertIsNone(partial["ladder"])
        self.assertEqual(partial["reason"], "incomplete_screen")
        all_unverified = {s["id"]: {"outcome": "U", "verified": False, "reason": "bad_signature"} for s in self.screen}
        failed = design.select(self.design, self.screen, all_unverified)
        self.assertIsNone(failed["ladder"])
        self.assertEqual(failed["reason"], "no_eligible_ladder")
        with self.assertRaisesRegex(ValueError, "complete frozen screen"):
            design.select(self.design, self.screen[:-1], results)
        with self.assertRaisesRegex(ValueError, "outside the screen"):
            design.select(self.design, self.screen, {"confirm--locked": {"id": "confirm--locked"}})

    def test_unresolved_and_unverified_limits_are_inclusive_with_strict_majority_resolved(self):
        for unresolved, unverified, issues in (
                (4, 1, []), (5, 1, ["over_20_percent_unresolved"]), (4, 2, ["over_5_percent_unverified"]),
                (10, 1, ["at_most_half_resolved", "over_20_percent_unresolved"])):
            games = [{"outcome": "U" if i < unresolved else "L", "verified": i >= unverified, "reason": "fixture"}
                     for i in range(20)]
            detail, loss = design._cell("sl", "9k", "top", None, {"B": games[:10], "W": games[10:]})
            self.assertEqual(detail["quality_failures"], issues)
            self.assertEqual(detail["eligible"], not issues)
            self.assertEqual(detail["score_bounds"], [0, unresolved / len(games)])
            self.assertEqual(loss, Fraction(1, 2))

    def test_exact_panel_tradeoffs_and_deterministic_ties_match_exhaustive_search(self):
        ranks, arms = RANKS[:4], design.ARMS[:3]
        keys = [("sl", r, arm, None) for r, arm in product(ranks, arms)]
        keys.extend(("self", f"{a}-{b}", strong, weak) for a, b in zip(ranks, ranks[1:])
                    for strong, weak in product(arms, repeat=2))
        rng = random.Random(20261213)
        fixtures = [dict.fromkeys(keys, Fraction(1, 7)), {}]
        for _ in range(35):
            fixtures.append({k: Fraction(rng.randrange(8), 17 if k[0] == "self" else 19)
                             for k in keys if rng.randrange(7)})
        for losses in fixtures:
            self.assertEqual(design._best_ladder(ranks, arms, losses)["ladder"], brute_force(ranks, arms, losses))


if __name__ == "__main__":
    unittest.main()
