import unittest

import numpy as np

from data import RELIABLE, load
from eval import Bootstrap, emission, fit_weights, blend, posterior, PATHS


class EvaluationTests(unittest.TestCase):
    def test_edge_likelihood_collects_clipped_mass(self):
        em = emission(RELIABLE)
        np.testing.assert_allclose(em.sum(axis=1), 1)
        np.testing.assert_allclose(em[0, :2], [0.95, 0.05])
        np.testing.assert_allclose(em[8, 7:], [0.05, 0.95])

    def test_noise_free_stream_is_well_supported(self):
        b = load("cal", 128)
        pp = posterior({"visual": b["history"], "telemetry": b["history"]}, ("visual", "telemetry"))
        np.testing.assert_allclose(pp.sum(axis=2), 1)
        target = b["future"][:,-1]
        # With noise, latent direction need not be unique even on a clean draw.
        support = np.sum(pp * (PATHS[None,None,:,-1] == target[:,:,None]), axis=2)
        self.assertTrue(np.all(support > 0))

    def test_simplex_recovers_boundary_and_multiway(self):
        rng = np.random.default_rng(88)
        p = rng.normal(size=(213, 2, 3))
        true = np.array([[1., 0, 0], [0.1, 0.2, 0.7]])
        y = (p * true).sum(axis=2)
        fit = fit_weights(p, y)
        np.testing.assert_allclose(fit, true, atol=1e-10)
        np.testing.assert_allclose(blend([p[:,:,j] for j in range(3)], fit), y, atol=1e-10)

    def test_bootstrap_keeps_paired_constant_gain(self):
        rng = np.random.default_rng(19)
        x = rng.random(42)
        ci = Bootstrap(42, 7, reps=100).mean(x + .5 - x)
        np.testing.assert_allclose(list(ci.values()), .5)
