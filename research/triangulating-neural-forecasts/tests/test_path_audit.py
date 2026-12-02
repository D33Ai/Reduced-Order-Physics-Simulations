"""Cross-check exact CNN path allocations against a numerical quadrature."""
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import intervene, load
from models import features, forward, load_model
from path_audit import decompose, endpoint


class PathAuditTests(unittest.TestCase):
    def test_integral_six_pixel_effects(self):
        weight_path = Path(__file__).resolve().parents[1] / "artifacts/weights/cnn_11.npz"
        _, params = load_model(weight_path)
        w = {k: v.astype(float) for k, v in params.items()}
        base = load("test", 1)
        edit = intervene(base, "visual", 0, 1)
        x = features("cnn", base["visual"], None)[0].astype(float)
        y = features("cnn", edit["visual"], None)[0].astype(float)
        with threadpool_limits(limits=1, user_api="blas"):
            exact, _ = decompose(w, x, y)
            np.testing.assert_allclose(exact.sum(axis=(0, 1)), endpoint(w, y)-endpoint(w, x), atol=1e-10)
            # The numerical check independently finite-differences the network in
            # each disappearing/appearing pixel direction, then integrates samples.
            levels = (np.arange(512)+0.5)/512
            path = x + levels[:, None, None] * (y-x)
            step_size = 1e-6
            for frame in range(3):
                cols = slice(frame*9, (frame+1)*9)
                for direction, source in enumerate((-x, y)):
                    delta = np.zeros_like(x)
                    if not np.array_equal(x[:, cols], y[:, cols]):
                        delta[:, cols] = source[:, cols]
                    def scores(z):
                        vals, _ = forward("cnn", w, z)
                        return np.clip(4*(vals+1), 0, 8)
                    numerical = (scores(path+step_size*delta)-scores(path-step_size*delta)).mean(0)/(2*step_size)
                    np.testing.assert_allclose(exact[frame, direction], numerical, atol=0.012)
