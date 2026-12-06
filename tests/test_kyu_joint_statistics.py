import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kyu_joint_schedule import digest, make_slots
from kyu_joint_statistics import ADJUSTED_ALPHA, CELLS, CONTROLS, EDGES, RANKS, analyze, select_method, target_score


def panel(stage, contenders, pairs, outcomes=None):
    methods = [*CONTROLS, *contenders]
    frozen = {
        "protocol": {"controls": list(CONTROLS), "candidate_order": contenders,
                     "seed_domain": "joint-statistics-test", "screen_pairs": [8], "confirm_pairs": [48]},
        "openings": [{"opening": i, "cohort": str(i % 2), "d4_sha256": digest(i), "actions": [*range(7), i+7]}
                     for i in range(1, 59)],
        "recipes": {m: {rank: [["raw", 1000]] for rank in RANKS} for m in methods},
    }
    slots = make_slots(frozen, stage, methods, pairs)
    first = min(s["opening"] for s in slots)
    receipts = {}
    for s in slots:
        side = int(s["stronger_color"] == "W")
        outcome = ("L" if side else "W") if outcomes is None else outcomes(s, s["opening"]-first, side)
        receipts[s["id"]] = {"outcome": outcome, "reason": "finished" if outcome != "U" else "cleanup", "verified": True}
    return slots, receipts


class JointCalibrationTests(unittest.TestCase):
    def test_each_rank_has_own_design_target_and_both_colors(self):
        self.assertEqual(len(CELLS), 23)
        self.assertEqual([target_score("sl", e) for e in RANKS], [.5] * 12)
        self.assertAlmostEqual(target_score("self", "12k-11k"), 1/(1+(2300/2400)**7))
        self.assertAlmostEqual(target_score("self", "2k-1k"), 1/(1+(1300/1400)**7))
        targets = [target_score("self", e) for e in EDGES]
        self.assertEqual(targets, sorted(targets))
        with self.assertRaises(ValueError):
            target_score("self", "1k-2k")

    def test_minimax_selection_then_average_then_frozen_order(self):
        order = ["specialist", "more_loss", "first", "second"]
        def outcomes(s, i, side):
            game = 2*i + side
            # Both balanced candidates lose .125 on SL; their self-play score is nearer its targets.
            win_counts = {"specialist": (4, 7), "more_loss": (5, 4), "first": (5, 5), "second": (5, 5)}
            sl, own = win_counts.get(s["method"], (4, 5))
            return "W" if game < (sl if s["panel"] == "sl" else own) else "L"

        slots, receipts = panel("screen", order, 4, outcomes)
        selection = select_method(slots, receipts, order)
        self.assertEqual(selection["selected"], "first")
        methods = selection["methods"]
        self.assertGreater(methods["specialist"]["minimax_loss"], methods["first"]["minimax_loss"])
        self.assertEqual(methods["more_loss"]["minimax_loss"], methods["first"]["minimax_loss"])
        self.assertGreater(methods["more_loss"]["average_loss"], methods["first"]["average_loss"])
        self.assertLess(methods["raw"]["minimax_loss"], methods["first"]["minimax_loss"])
        self.assertEqual(select_method(reversed(slots), receipts, ["second", "first", "more_loss", "specialist"])["selected"],
                         "second")

    def test_missing_fault_draw_and_unresolved_share_original_denominator(self):
        slots, receipts = panel("screen", ["candidate"], 4)
        rows = sorted((s for s in slots if s["method"] == "candidate" and s["edge"] == "12k"),
                      key=lambda s: (s["opening"], s["stronger_color"]))
        del receipts[rows[0]["id"]]
        receipts[rows[1]["id"]] = {"outcome": "W", "reason": "engine_crash", "verified": False}
        receipts[rows[2]["id"]] = {"outcome": "U", "reason": "cleanup", "verified": True}
        receipts[rows[3]["id"]]["outcome"] = "D"
        result = analyze(slots, receipts, ["candidate"], repeats=100)
        cell = next(c for c in result["stages"]["screen"]["cells"]
                    if c["method"] == "candidate" and c["edge"] == "12k")
        self.assertEqual(cell["counts"], {"W": 2, "L": 2, "D": 1, "U": 3, "verified": 6, "N": 8})
        self.assertEqual(cell["by_color"]["B"]["U"], 2)
        self.assertEqual(cell["by_color"]["W"]["U"], 1)
        self.assertEqual(cell["unresolved_reasons"], {"cleanup": 1, "engine_crash": 1, "missing_receipt": 1})
        self.assertEqual(cell["score_bounds"], [2.5/8, 5.5/8])
        self.assertEqual(cell["distance_bounds"], [0, 1.5/8])
        self.assertEqual(result["selection"]["selected"], "candidate")
        self.assertEqual(result["confirmation"]["verdict"], "not_scheduled")
        json.dumps(result, allow_nan=False)

    def test_each_panel_and_each_cell_must_meet_its_own_quality_floor(self):
        slots, receipts = panel("screen", ["faults", "uncertain", "one_cell"], 4)
        faults = [s for s in slots if s["method"] == "faults" and s["panel"] == "sl"][:5]
        for s in faults:
            receipts.pop(s["id"])
        for s in slots:
            if ((s["method"] == "uncertain" and s["panel"] == "self" and s["opening"] == 3)
                    or (s["method"] == "one_cell" and s["edge"] == "12k" and s["stronger_color"] == "B")):
                receipts[s["id"]]["outcome"] = "U"
        selection = select_method(slots, receipts, ["faults", "uncertain", "one_cell"])
        self.assertIsNone(selection["selected"])
        self.assertIn("sl: more than 5% unverified", selection["methods"]["faults"]["quality_failures"])
        self.assertIn("self: more than 20% unresolved", selection["methods"]["uncertain"]["quality_failures"])
        self.assertIn("sl: at most half resolved in a cell", selection["methods"]["one_cell"]["quality_failures"])

        confirm, evidence = panel("confirm", [], 8)
        result = analyze(slots+confirm, {**receipts, **evidence}, ["faults", "uncertain", "one_cell"],
                         selected=None, repeats=100)
        self.assertEqual(result["confirmation"]["verdict"], "controls_only")
        self.assertEqual(set(result["stages"]["confirm"]["methods"]), {"raw", "legacy"})
        self.assertEqual(len(result["stages"]["confirm"]["cells"]), 46)
        compare, = result["confirmation"]["comparisons"]
        self.assertEqual((compare["method"], compare["control"]), ("legacy", "raw"))
        self.assertEqual(compare["metrics"]["minimax"]["pointwise_95"], [-1, 1])

    def test_reject_damaged_pair_or_contaminated_confirmation(self):
        slots, receipts = panel("screen", ["a"], 2)
        with self.assertRaisesRegex(ValueError, "scheduled ID"):
            select_method(slots + slots[:1], receipts, ["a"])
        with self.assertRaisesRegex(ValueError, "unscheduled"):
            select_method(slots, {**receipts, "extra": {}}, ["a"])
        with self.assertRaisesRegex(ValueError, "all 23 cells"):
            select_method(slots[1:], {s["id"]: receipts[s["id"]] for s in slots[1:]}, ["a"])
        s = slots[0]
        with self.assertRaisesRegex(ValueError, "player seeds"):
            select_method([{**s, "seeds": {**s["seeds"], "W": 0}}, *slots[1:]], receipts, ["a"])
        sl = next(s for s in slots if s["panel"] == "sl")
        with self.assertRaisesRegex(ValueError, "starting position"):
            select_method([{**s, "opening_actions": [5]} if s == sl else s for s in slots], receipts, ["a"])

        held, evidence = panel("confirm", ["a"], 2)
        with self.assertRaisesRegex(ValueError, "selection differs"):
            analyze(slots+held, {**receipts, **evidence}, ["a"], repeats=10, selected=None)
        with self.assertRaisesRegex(ValueError, "Only screening slots"):
            select_method(slots+held, {**receipts, **evidence}, ["a"])
        leaked = next(s for s in slots if s["method"] == "a")
        victim = next(s for s in held if s["panel"] == leaked["panel"] and s["edge"] == leaked["edge"]
                      and s["stronger_color"] == leaked["stronger_color"])
        for s in held:
            if all(s[k] == victim[k] for k in ("panel", "edge", "opening", "stronger_color")):
                s["seeds"] = dict(leaked["seeds"])
        with self.assertRaisesRegex(ValueError, "share an opening block or player-seed"):
            analyze(slots+held, {**receipts, **evidence}, ["a"], repeats=10)

    def test_draw_entire_shared_blocks_for_paired_confirmation(self):
        sl_wins = {"raw": [0, 1, 0, 2, 1, 2, 0, 1], "a": [0, 2, 2, 1, 2, 0, 0, 1]}
        self_wins = {"raw": [1, 2, 0, 0, 1, 2, 0, 0], "a": [2, 1, 2, 0, 1, 2, 0, 1]}
        def outcomes(s, i, side):
            counts = sl_wins if s["panel"] == "sl" else self_wins
            return "W" if side < counts.get(s["method"], [1]*8)[i] else "L"

        slots, receipts = panel("screen", ["a", "loser"], 4)
        held, evidence = panel("confirm", ["a"], 8, outcomes)
        repeats = 500
        result = analyze(slots+held, {**receipts, **evidence}, ["a", "loser"], repeats=repeats, selected="a")
        self.assertEqual(len(result["stages"]["confirm"]["cells"]), 69)
        self.assertTrue(result["confirmation"]["fewer_than_20_pairs"])
        self.assertEqual(result["confirmation"]["verdict"], "inconclusive")
        # Independently reconstruct both family means from the same independently drawn cohort blocks.
        rng = np.random.default_rng(result["stages"]["confirm"]["bootstrap_seed"])
        first = min(s["opening"] for s in held)
        blocks = []
        for label in ("0", "1"):
            indices = sorted({s["opening"]-first for s in held if s["cohort"] == label})
            blocks.append(rng.choice(indices, size=(repeats, len(indices)), replace=True))
        sampled = np.concatenate(blocks, axis=1)
        targets = np.array([target_score("self", edge) for edge in EDGES])
        def losses(method):
            sl = abs(np.array(sl_wins[method])[sampled].mean(axis=1)/2 - .5)
            own_score = np.array(self_wins[method])[sampled].mean(axis=1)/2
            own = abs(own_score[:, None] - targets).mean(axis=1)
            return [sl, own, np.maximum(sl, own)]
        candidate_losses, control_losses = losses("a"), losses("raw")
        compare = next(row for row in result["confirmation"]["comparisons"] if row["control"] == "raw" and row["method"] == "a")
        for metric, candidate, control in zip(("sl", "self", "minimax"), candidate_losses, control_losses):
            difference = candidate - control
            data = compare["metrics"][metric]
            np.testing.assert_allclose(data["pointwise_95"], np.quantile(difference, [.025, .975]), atol=1e-12)
            self.assertAlmostEqual(data["simultaneous_upper"], np.quantile(difference, 1-ADJUSTED_ALPHA))

    def test_materially_worse_heldout_method_is_reported_as_adverse(self):
        from review_kyu_joint import finding
        slots, receipts = panel("screen", ["a"], 4)
        def scores(slot, index, side):
            wins = (1, 2, 2, 2) if slot["method"] == "a" else (0, 1, 1, 2)
            return "W" if side < wins[index % 4] else "L"
        held, evidence = panel("confirm", ["a"], 32, scores)
        result = analyze(slots + held, {**receipts, **evidence}, ["a"], repeats=1000, selected="a")
        confirmation = result["confirmation"]
        self.assertEqual(confirmation["verdict"], "adverse")
        joint_harms = [r for r in confirmation["adverse_comparisons"] if r["metric"] == "minimax"]
        self.assertEqual({r["control"] for r in joint_harms}, {"raw", "legacy"})
        self.assertTrue(all(r["simultaneous_lower"] > 0 for r in joint_harms))
        self.assertIn("Set aside", finding(result))
        self.assertIn("Raw sampling", finding(result))

    def test_constant_scores_and_too_few_pairs_cannot_establish_calibration(self):
        slots, receipts = panel("screen", ["a"], 2)
        held, evidence = panel("confirm", ["a"], 4)
        result = analyze(slots+held, {**receipts, **evidence}, ["a"], repeats=100)
        cell = result["stages"]["confirm"]["cells"][0]
        self.assertEqual(cell["interval_methods"], ["hoeffding", "hoeffding"])
        lo, hi = cell["score_interval_95"]
        self.assertLess(lo, .5)
        self.assertGreater(hi, .5)
        confirm = result["confirmation"]
        self.assertEqual(confirm["verdict"], "descriptive_only")
        self.assertFalse(confirm["strict_dominance"])
        self.assertFalse(confirm["sufficient_pairs_and_cohorts"])
        metric = confirm["comparisons"][0]["metrics"]["sl"]
        self.assertEqual(metric["endpoint_methods"], ["logical_bound", "logical_bound"])
        self.assertEqual(metric["simultaneous_upper"], 1)

    def test_supported_joint_calibration_requires_both_controls_and_both_panels(self):
        slots, receipts = panel("screen", ["a"], 4)
        def outcomes(s, i, side):
            if s["method"] == "a":
                win = side == 0 or (s["panel"] == "self" and i % 5 == 0)
            else:
                win = i % 6 == 0 and side == 0
            return "W" if win else "L"
        held, evidence = panel("confirm", ["a"], 32, outcomes)
        original = analyze(slots+held, {**receipts, **evidence}, ["a"], repeats=500)
        confirm = original["confirmation"]
        self.assertEqual(confirm["verdict"], "supported_tradeoff")
        self.assertTrue(confirm["strict_dominance"])
        self.assertTrue(confirm["minimax_gain_at_least_3pp_against_both_controls"])
        self.assertFalse(confirm["fewer_than_20_pairs"])
        json.dumps(original, allow_nan=False)
        for s in held:
            if s["method"] == "legacy" and s["panel"] == "sl":
                evidence.pop(s["id"])
        failed = analyze(slots+held, {**receipts, **evidence}, ["a"], repeats=100)["confirmation"]
        self.assertEqual(failed["verdict"], "descriptive_only")
        self.assertFalse(failed["passes_quality"])
        self.assertFalse(failed["strict_dominance"])


if __name__ == "__main__":
    unittest.main()
