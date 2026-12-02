from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from kenggo.continuation_data import reference
from kenggo.learning_review import read_review
from kenggo.rank_diagnostic_results import paired_contrasts, swap_cells


class RankDiagnosticResultTests(unittest.TestCase):
    def test_exported_payload_can_be_read_as_historical_evidence(self):
        template = Path(__file__).resolve().parents[1] / "tools/rank_diagnostics_review.html"
        payload = '{"training":{},"evaluations":{}}'
        with TemporaryDirectory() as directory:
            page = Path(directory) / "review.html"
            page.write_text(template.read_text().replace("__RANK_DIAGNOSTICS__", payload))
            data, _ = read_review(reference(page))
        self.assertEqual(data, {"training": {}, "evaluations": {}})

    def test_contrast_assigns_unresolved_in_opposite_directions(self):
        # Two color pairs for each setting, expressed as the confirmed and possible win fractions.
        blocks = {"12k": [[0, .5], [0, 0]], "6k": [[.5, .5], [0, 1]], "1k": [[1, 1], [1, 1]]}
        results = paired_contrasts(blocks, 7)
        self.assertEqual(results["6k-12k"]["bounds"], [0, .75])
        self.assertEqual(results["1k-12k"]["bounds"], [.75, 1])
        self.assertEqual(results["1k-6k"]["bounds"], [.25, .75])

    def test_resampling_respects_common_blocks_for_both_arms(self):
        fixed = np.array([[0., 0.], [1., 1.]] * 10)
        results = paired_contrasts({"12k": fixed, "6k": fixed, "1k": fixed[::-1]}, 3)
        paired = results["6k-12k"]
        self.assertEqual(paired["bounds"], [0., 0.])
        self.assertEqual(paired["interval_methods"], ["hoeffding", "hoeffding"])
        self.assertEqual(results["1k-12k"]["interval_methods"], ["paired_block_bootstrap"] * 2)

    def test_rank_swap_weights_games_equally_and_keeps_paired_actions(self):
        ranks = ("12k", "6k", "1k")
        def row(game, top):
            return {"kind": "development", "rank": "12k", "game": game, "ply": 0,
                    "top": dict(zip(ranks, top)), "pass_probability": dict.fromkeys(ranks, .1),
                    "nll": dict(zip(ranks, [2., 4., 1.])),
                    "total_variation": {"12k/6k": .5, "12k/1k": .5, "6k/1k": .2}}
        groups = {("population", "12k"): [row("A", [0, 0, 0])] * 8 + [row("B", [0, 1, 1])]}
        result = swap_cells(groups, seed=7, overall=True)
        metrics = result["all"]["overall"]
        self.assertEqual(metrics["top_12k/1k"][0], .5)
        self.assertEqual(metrics["nll_change_12k/1k"], [-1., -1., -1.])
        self.assertEqual(metrics["true_rank_advantage"], [.5, .5, .5])
        self.assertEqual(result["181+"]["cells"][0]["metrics"], {})


if __name__ == "__main__":
    unittest.main()
