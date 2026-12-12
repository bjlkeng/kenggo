from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path[:0] = [str(TOOLS / "light_direct_100"), str(TOOLS)]
import publish
import results
import study
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_schedule import CONFIG, digest
from kyu_joint_statistics import CELLS


def freeze_fixture():
    config = read(CONFIG)
    deck = [{"opening": i, "cohort": "a" if i % 2 else "b", "actions": list(range(8)), "d4_sha256": digest(i)}
            for i in range(1, 115)]
    return {"protocol": config, "openings": deck, "recipes": {study.METHOD: {f"{i}k": [["greedy", 1000]]
                                                                            for i in range(1, 13)}}}


class LightDirectTest(unittest.TestCase):
    def test_every_cell_uses_both_colors_on_each_of_50_new_blocks(self):
        frozen = freeze_fixture()
        slots = study.fixed_slots(frozen)
        pairs = Counter((s["panel"], s["edge"], s["opening"], s["stronger_color"]) for s in slots)
        expected = {(p, e, i, c): 1 for p, e in CELLS for i in range(23, 73) for c in ("B", "W")}
        self.assertEqual(pairs, expected)
        self.assertEqual(len({s["id"] for s in slots}), 2300)
        self.assertEqual(len({v for s in slots for v in s["seeds"].values()}), 4600)

    def test_interrupted_run_keeps_all_2300_slots_in_the_score_and_chart(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "blocks").mkdir()
            frozen = freeze_fixture()
            create(root / "freeze.json", frozen)
            slots = study.fixed_slots(frozen)
            ids = [s["id"] for s in slots]
            create(root / "schedule-v1.json", {"slots": ids})
            design = {"schedule_file_sha256": fingerprint(root / "schedule-v1.json"),
                      "schedule": {"slots_sha256": digest(slots)}, "bootstrap_replicates": 25}
            create(root / "inputs-v1.json", design)
            pin = fingerprint(root / "inputs-v1.json")
            create(root / "service-costs-v1.json", {"inputs_sha256": pin, "invocation": "test"})
            row = {"id": ids[0], "verified": True, "outcome": "W", "reason": "clean"}
            out = root / "summary.json"
            with patch.object(study, "FREEZE", fingerprint(root / "freeze.json")), patch(
                    "kyu_joint_evidence.reduce_all", return_value=(slots[:92], {ids[0]: row})) as replay:
                results.analyze(root, pin, out)
            self.assertTrue(replay.call_args.kwargs["replay"])
            summary = read(out)
            self.assertEqual(summary["scheduled"], 2300)
            self.assertEqual(summary["outcome_reasons"], {"not_started": 2299})
            cells = summary["analysis"]["cells"]
            cell = next(c for c in cells if c["edge"] == slots[0]["edge"] and c["panel"] == slots[0]["panel"])
            self.assertEqual(cell["score_bounds"], [.01, 1.])
            self.assertEqual(cell["counts"]["U"], 99)
            chart = publish.chart(cells)
            self.assertEqual(chart.count('class="row"'), 23)
            self.assertEqual(chart.count('class="goal"'), 23)
            self.assertIn("1k vs 2k", chart)
            self.assertIn("2k vs 3k", chart)
