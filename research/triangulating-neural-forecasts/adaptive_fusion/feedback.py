"""Causal output-only fusion for chronologically ordered forecast episodes."""

import operator

import numpy as np


def feedback_fuse(cnn, world, targets, initial_cnn_weight_xy, window=32, label_lag=1):
    """Return predictions and CNN weights, both (episodes, 2) arrays.

    The weight for episode t uses at most `window` resolved episodes, ending
    at t - label_lag. With label_lag=1, the preceding episode's outcome is
    available. For axes on which experts agree throughout the available
    history, use the supplied nominal weight. Inputs are finite coordinates.
    """
    window = operator.index(window)
    label_lag = operator.index(label_lag)
    if window < 1 or label_lag < 1:
        raise ValueError("window and label_lag must be positive integers")

    cnn, world, targets = (np.asarray(values, dtype=float) for values in (cnn, world, targets))
    if cnn.ndim != 2 or cnn.shape[1] != 2 or world.shape != cnn.shape or targets.shape != cnn.shape:
        raise ValueError("cnn, world and targets must have matching (episodes, 2) shapes")
    nominal = np.asarray(initial_cnn_weight_xy, dtype=float)
    if nominal.shape != (2,) or not np.all((nominal >= 0) & (nominal <= 1)):
        raise ValueError("initial_cnn_weight_xy must have two weights in [0, 1]")
    if not all(np.all(np.isfinite(values)) for values in (cnn, world, targets)):
        raise ValueError("forecast and target coordinates must be finite")

    # The clipped scalar least-squares minimizer on each axis is
    # sum((cnn-world)*(target-world)) / sum((cnn-world)**2).
    difference = cnn - world
    end = np.maximum(0, np.arange(len(cnn)) + 1 - label_lag)
    start = np.maximum(0, end - window)

    def resolved_sum(values):
        cumulative = np.vstack((np.zeros((1, 2)), np.cumsum(values, axis=0)))
        return cumulative[end] - cumulative[start]

    numerator = resolved_sum(difference * (targets - world))
    denominator = resolved_sum(difference ** 2)
    weights = np.broadcast_to(nominal, cnn.shape).copy()
    np.divide(numerator, denominator, out=weights, where=denominator > 0)
    np.clip(weights, 0, 1, out=weights)
    return world + weights * difference, weights


def _check():
    rng = np.random.default_rng(702)
    cnn, world, targets = rng.normal(size=(3, 24, 2))
    prior = np.array([0.8, 0.2])
    cutoff = 11
    for lag in (1, 3):
        predictions, weights = feedback_fuse(cnn, world, targets, prior, 4, lag)
        changed = targets.copy()
        changed[cutoff:] = 9.0 + targets[cutoff:][::-1]
        new_predictions, new_weights = feedback_fuse(cnn, world, changed, prior, 4, lag)
        for before, after in ((predictions, new_predictions), (weights, new_weights)):
            np.testing.assert_array_equal(before[:cutoff + lag], after[:cutoff + lag])
        for t in range(len(cnn)):
            end = max(0, t - lag + 1)
            past = slice(max(0, end - 4), end)
            expected = prior.copy()
            for axis in range(2):
                d = cnn[past, axis] - world[past, axis]
                if d @ d > 0:
                    expected[axis] = np.clip(d @ (targets[past, axis] - world[past, axis]) / (d @ d), 0, 1)
            np.testing.assert_allclose(weights[t], expected, atol=1e-12)
    _, tied = feedback_fuse(cnn, cnn, targets, prior)
    np.testing.assert_array_equal(tied, np.broadcast_to(prior, tied.shape))
    print("Passed delayed feedback, explicit rolling fit and degenerate-history checks.")


if __name__ == "__main__":
    _check()
