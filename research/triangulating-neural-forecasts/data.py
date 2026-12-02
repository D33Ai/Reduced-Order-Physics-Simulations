"""Reflecting-puck simulator and two independently corrupted observation streams."""
from operator import index

import numpy as np


SIZE = 9
MAX_COORD = SIZE - 1
SPLIT_SEEDS = {"train": 71011, "cal": 71023, "test": 71039, "shift": 71059}
RELIABLE = np.array([0.05, 0.90, 0.05])
WEAK = np.array([0.15, 0.20, 0.30, 0.20, 0.15])
SHIFTED_WEAK = np.array([0.07, 0.13, 0.16, 0.28, 0.16, 0.13, 0.07])


def reflect(initial, velocity, times):
    """Return positions on the reflecting lattice, shape (episodes, times, 2)."""
    raw = initial[:, None, :] + velocity[:, None, :] * np.asarray(times)[None, :, None]
    period = 2 * MAX_COORD
    return MAX_COORD - np.abs(np.mod(raw, period) - MAX_COORD)


def _sensor(history, laws, generators):
    sensor = np.empty_like(history)
    for axis, (law, rng) in enumerate(zip(laws, generators)):
        offsets = np.arange(len(law)) - len(law) // 2
        errors = rng.choice(offsets, size=history.shape[:2], p=law)
        sensor[:, :, axis] = np.clip(history[:, :, axis] + errors, 0, MAX_COORD)
    return sensor


def load(split, n):
    """Create n episodes. Keep history/future exclusively as evaluation or target data."""
    if split not in SPLIT_SEEDS:
        raise ValueError(f"split must be one of {tuple(SPLIT_SEEDS)}")
    n = index(n)
    if n < 0:
        raise ValueError("n must be nonnegative")
    seed = np.random.SeedSequence(SPLIT_SEEDS[split])
    pos_rng, vel_rng, v_x, v_y, t_x, t_y = map(np.random.default_rng, seed.spawn(6))
    initial = pos_rng.integers(SIZE, size=(n, 2), dtype=np.int64)
    velocity = 2 * vel_rng.integers(2, size=(n, 2), dtype=np.int64) - 1
    path = reflect(initial, velocity, np.arange(6))
    history, future = path[:, :3].copy(), path[:, 3:].copy()
    weak = SHIFTED_WEAK if split == "shift" else WEAK
    return {
        "visual": _sensor(history, (RELIABLE, weak), (v_x, v_y)),
        "telemetry": _sensor(history, (weak, RELIABLE), (t_x, t_y)),
        "history": history,
        "future": future,
    }


def render(visual):
    """Rasterize observations into (episode, time, y, x), with a single 1 per frame."""
    visual = np.asarray(visual)
    if visual.ndim != 3 or visual.shape[1:] != (3, 2):
        raise ValueError("expected observed coordinates of shape (n,3,2)")
    if not np.issubdtype(visual.dtype, np.integer) or np.any((visual < 0) | (visual > MAX_COORD)):
        raise ValueError("coordinates must be integers in [0,8]")
    result = np.zeros((len(visual), 3, SIZE, SIZE), dtype=np.float32)
    result[np.arange(len(visual))[:, None], np.arange(3), visual[:, :, 1], visual[:, :, 0]] = 1
    return result


def intervene(batch, stream, axis, delta):
    """Shift one observed sensor axis across every visible frame. Physical state is fixed."""
    if stream not in ("visual", "telemetry"):
        raise ValueError("stream must be visual or telemetry")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 (x) or 1 (y)")
    delta = index(delta)
    observed = batch[stream].copy()
    observed[:, :, axis] = np.clip(observed[:, :, axis] + delta, 0, MAX_COORD)
    return {**batch, stream: observed}


def serialize(telemetry):
    """Yield compact UTF-8 text reports using only noisy telemetry coordinates."""
    return [
        " ".join(f"t{t} x{x} y{y}" for t, (x, y) in enumerate(episode))
        for episode in telemetry
    ]
