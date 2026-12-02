"""Numerical checks for custom derivatives, observation isolation, and rollout replay."""
import unittest

import numpy as np

from data import load
from models import KINDS, features, forward, gradients, initialize, predict


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.data = load("train", 12)
        self.rng = np.random.default_rng(123)

    def test_input_channels(self):
        v, t = self.data["visual"], self.data["telemetry"]
        np.testing.assert_array_equal(features("cnn", v, t), features("cnn", v, 8-t))
        np.testing.assert_array_equal(features("world", v, t), features("world", 8-v, t))

    def test_gradients_at_nonzero_weights(self):
        for kind in KINDS:
            w = {k: a.astype(np.float64) for k, a in initialize(kind, self.rng).items()}
            x = features(kind, self.data["visual"], self.data["telemetry"]).astype(np.float64)
            out, cache = forward(kind, w, x)
            target = self.rng.normal(size=out.shape)
            g = gradients(kind, w, cache, 2 * (out-target) / out.size)
            def loss():
                return np.mean((forward(kind, w, x)[0] - target) ** 2)
            # The max-magnitude entry avoids trivial zero gradients. A bias may
            # sit at the ReLU kink on an empty raster, so compare smooth weights.
            for key in [k for k in w if k.startswith("W")]:
                ix = np.unravel_index(np.abs(g[key]).argmax(), g[key].shape)
                old = w[key][ix]
                eps = 1e-6
                w[key][ix] = old + eps
                high = loss()
                w[key][ix] = old - eps
                low = loss()
                w[key][ix] = old
                with self.subTest(kind=kind, key=key):
                    self.assertAlmostEqual(float(g[key][ix]), (high-low)/(2*eps), places=6)

    def test_rollout(self):
        w = initialize("world", self.rng)
        v, t = self.data["visual"], self.data["telemetry"]
        h = np.tanh(features("world", v, t) @ w["Wenc"] + w["benc"])
        expected = []
        for _ in range(3):
            p = h @ w["Wout"] + w["bout"]
            expected.append(np.clip((p+1)*4, 0, 8))
            h = np.tanh(h @ w["Wstep"] + p @ w["Wpos"] + w["bstep"])
        expected = np.stack(expected, axis=1)
        np.testing.assert_allclose(predict(("world", w), v, t, rollout=True), expected, atol=1e-6)
        np.testing.assert_allclose(predict(("world", w), v, t), expected[:, -1], atol=1e-6)
