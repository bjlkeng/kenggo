import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tools import persona_technical as report


class TechnicalReportTests(unittest.TestCase):
    def test_projection_preserves_distances_in_full_basis(self):
        data = np.random.default_rng(1).normal(size=(120, 8))
        pc, variance = report.pca(data)
        np.testing.assert_allclose(report.distances(pc), report.distances(data))
        self.assertAlmostEqual(variance.sum(), 1)
        self.assertAlmostEqual(report.retention(data, pc), 1)
        self.assertFalse((report.neighbors(data) == np.arange(120)[:, None]).any())

    def test_tsne_affinities_and_fixed_seed(self):
        data = np.random.default_rng(2).normal(size=(32, 8))
        p = report.affinity(data, 20)
        self.assertAlmostEqual(p.sum(), 1)
        np.testing.assert_array_equal(p.T, p)
        self.assertFalse(p.diagonal().any())
        self.assertTrue((p >= 0).all())
        with self.assertRaises(ValueError):
            report.affinity(data, len(data))
        first = report.tsne(data)
        self.assertEqual(first.shape, (32, 2))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, report.tsne(data))

    def test_cohort_order_and_invalid_embedding(self):
        saved = {k: {40: torch.arange(i, i+60)[:, None].repeat(1, 8).float()}
                 for k, i in (("known", 0), ("new", 60))}
        x = report.ordered_vectors(saved)
        self.assertEqual(report.label(67), "6k H")
        self.assertEqual(report.label(119), "1k J")
        np.testing.assert_array_equal(x[[0, 5, 10, 67, 119], 0], [0, 60, 5, 92, 119])
        saved["new"][40][2, 1] = torch.nan
        with self.assertRaises(ValueError):
            report.ordered_vectors(saved)

    def test_rank_adjustment_separates_group_and_individual_trends(self):
        for size in (5, 10):
            effect = np.tile(np.arange(size), 12)
            rank = np.repeat(np.arange(12) * 100, size)
            self.assertAlmostEqual(report.correlation(rank + effect, rank - effect), -1)

    def test_mover_perspective_boundaries_pass_and_local_opponents(self):
        ply = [0, 19, 20, 59, 60, 179, 180, 30]
        board = np.zeros((len(ply), 4, 19, 19), dtype=np.uint8)
        board[2, 1, 0, 1:4] = 1
        board[3, 1, 9, 10:13] = 1
        board[3, 0, 9, 8] = 1
        board[4, 1, 17, 17] = 1
        scalars = np.zeros((len(ply), 16))
        scalars[:, 5] = ply
        actions = [3*19+3, 15*19+16, 0, 180, 360, 1, 2, 361]
        previous = [-1, 100, 7, 361, 360-6, 360, 0, 0]
        data = dict(target=np.array(actions), board=board, scalars=scalars,
                    history_actions=np.array(previous)[:, None])
        np.testing.assert_array_equal(report.later_counts(data),
            [[2, 2], [1, 2], [1, 2], [0, 2], [2, 4], [1, 4], [2, 4], [1, 4], [2, 3]])

    def test_export_preserves_sealed_files(self):
        for name in ("index.html", "index.manifest.json"):
            with tempfile.TemporaryDirectory() as directory:
                file = Path(directory) / name
                file.write_text("sealed")
                with self.assertRaises(FileExistsError):
                    report.build(file.parent)
                self.assertEqual(file.read_text(), "sealed")
