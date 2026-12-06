from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kyu_cross_rank_runtime import create, read
from kyu_joint_evidence import admit, admitted, signatures, technical_slots
from kyu_joint_schedule import CONFIG, deal, digest, make_slots, old_inputs, recipe
from run_kyu_joint import pair_budget


def make_row(i, cohort):
    return {"cohort": cohort, "actions": list(range(8)), "snapshot": digest(i),
            **{k: digest([k, i]) for k in ("source_id_sha256", "canonical_sha256", "sgf_sha256", "d4_sha256")}}


class JointScheduleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(CONFIG)
        self.methods = self.cfg["controls"] + self.cfg["candidate_order"]
        old = old_inputs(self.cfg)
        self.recipes = {m: {r: recipe(m, r, self.cfg, old["selected_rules"]) for r in old["selected_rules"]}
                        for m in self.methods}
        self.pop = {k: [make_row(i, k) for i in range(base, base+75)] for k, base in (("a", 0), ("b", 100))}
        self.deck = deal(self.pop, [], self.cfg)
        self.frozen = {"protocol": self.cfg, "openings": self.deck, "recipes": self.recipes}

    def test_draw_excludes_old_openings_and_symmetries(self):
        old = {**make_row(500, "z"), "d4_sha256": self.deck[0]["d4_sha256"]}
        rows = deal(self.pop, [old], self.cfg)
        self.assertEqual(len(rows), 114)
        self.assertNotIn(old["d4_sha256"], [r["d4_sha256"] for r in rows])
        self.assertTrue(all({r["cohort"] for r in rows[i:i+2]} == {"a", "b"} for i in range(0, 114, 2)))

    def test_reproduces_exact_legacy_arms_and_integer_mixtures(self):
        for r, arm in old_inputs(self.cfg)["selected_rules"].items():
            self.assertEqual(self.recipes["legacy"][r], [[arm, 1000]])
            self.assertEqual(self.recipes["raw"][r], [["raw", 1000]])
        for m in self.cfg["ramp_knots"]:
            for r, weights in zip(self.cfg["ramp_ranks"], self.cfg["ramp_knots"][m], strict=True):
                self.assertEqual(dict(self.recipes[m][f"{r}k"]), weights)
            for v in self.recipes[m].values():
                self.assertEqual(sum(s for _, s in v), 1000)
                self.assertTrue(all(type(s) is int and s > 0 for _, s in v))

    def test_probe_holdout_and_cost_gate_use_separate_original_slots(self):
        probe = technical_slots(self.frozen)
        screen = make_slots(self.frozen, "screen", self.methods, 2)
        held = make_slots(self.frozen, "confirm", ["raw", "legacy", "gentle"], 8)
        self.assertEqual((len(probe), len(screen), len(held)), (8, 736, 1104))
        for left, right in ((probe, screen), (probe, held), (screen, held)):
            for k in ("id", "opening", "block_sha256"):
                self.assertTrue({s[k] for s in left}.isdisjoint(s[k] for s in right))
            self.assertTrue({v for s in left for v in s["seeds"].values()}.isdisjoint(
                v for s in right for v in s["seeds"].values()))
        self.assertEqual(pair_budget([2, 4, 6, 8], 2, 53, 10, 1.3), 6)
        self.assertEqual(pair_budget([2, 4, 8], 0, 25, 10, 1.3), 0)
        self.assertEqual(pair_budget([2, 4, 6], 2, -1, 10, 1.3), 2)

    def test_admitted_ids_match_frozen_slot_order_and_never_repeat(self):
        spec = {"stage": "screen", "methods": self.methods, "pairs": 2, "offset": 0}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "schedules").mkdir()
            rows = admit(run, self.frozen, "pin", "01-screen-gate", spec)
            self.assertEqual(admitted(run, self.frozen, "pin"), rows)
            with self.assertRaises(FileExistsError):
                admit(run, self.frozen, "pin", "01-screen-gate", spec)
            create(run / "schedules/02-screen-tail.json", {"name": "02-screen-tail", "freeze_sha256": "pin",
                                                          **spec, "slots": [s["id"] for s in rows]})
            with self.assertRaisesRegex(ValueError, "Admission"):
                admitted(run, self.frozen, "pin")

    def test_missing_or_reordered_pool_signatures_are_rejected(self):
        slots = [{"id": "one"}, {"id": "two"}]
        affinities = [[0, 1, 2, 3, 6, 7, 8, 9]] * 2
        returns = [{"id": s["id"], "receipt_sha256": digest(s["id"])} for s in slots]
        batch = {"rows": returns, "batch_histogram": {"1": 4}, "worker_affinities": affinities}
        self.assertEqual(signatures(batch, slots)["one"], digest("one"))
        with self.assertRaises(ValueError):
            signatures({**batch, "rows": returns[::-1]}, slots)
