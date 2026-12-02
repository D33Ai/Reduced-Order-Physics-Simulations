import unittest

import numpy as np

from geometry import fit_readout, prototypes, relative_distance, score


class GeometryTests(unittest.TestCase):
    def test_exact_distance_identity(self):
        rng = np.random.default_rng(71)
        hidden, anchors = rng.normal(size=(20, 8)), rng.normal(size=(4, 8))
        distances = ((hidden[:, None, :] - anchors) ** 2).sum(axis=2)
        np.testing.assert_allclose(relative_distance(hidden, anchors),
                                   distances[:, 1:] - distances[:, :1], atol=1e-10)

    def test_calibration_quadrants_and_sparse_anchor(self):
        labels = np.repeat([[0, 2], [0, 4], [4, 0], [4, 4]], 16, axis=0)
        anchors, counts = prototypes(labels, labels)
        np.testing.assert_array_equal(anchors, labels[::16])
        np.testing.assert_array_equal(counts, [16, 16, 16, 16])
        with self.assertRaises(ValueError):
            prototypes(labels[:-1], labels[:-1])

    def test_readout_and_score(self):
        rng = np.random.default_rng(83)
        x = rng.normal(size=(200, 3))
        y = 3 + x @ rng.normal(size=(3, 2))
        w, b = fit_readout(x[:100], y[:100])
        actual = y[100:]
        error = np.mean((x[100:] @ w + b - actual) ** 2, axis=1)
        self.assertGreater(score(error, actual)["r2"], 0.9999999)
        centered = np.mean((actual - actual.mean(axis=0)) ** 2, axis=1)
        self.assertAlmostEqual(score(centered, actual)["r2"], 0)
