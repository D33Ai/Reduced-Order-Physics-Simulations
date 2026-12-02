"""Train and replay the three small supervised neural models using NumPy.

Positions use (x,y) in grid units externally and [-1,1] normalization in the loss.
The open-loop world transition feeds its own predicted position back on each step.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import load, render


KINDS = ("cnn", "world", "mlp")
SEEDS = (11, 29, 47)
SIZES = {"train": 8192, "cal": 1024, "test": 2048, "shift": 2048}
EPOCHS = {"cnn": 48, "world": 64, "mlp": 56}


def features(kind, visual, telemetry):
    """Prepare only the observation channels available to this member."""
    if kind == "cnn":
        # Unroll 3x3 stride-2 receptive fields. Linear multiplication below is
        # equivalent to a learnable padded 2-D cross-correlation on three frames.
        images = render(visual).astype(np.float32)
        images = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(images, (3, 3), axis=(2, 3))
        patches = windows[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5)
        return np.ascontiguousarray(patches.reshape(len(visual), 25, 27))
    tracks = telemetry if kind == "world" else np.concatenate((visual, telemetry), axis=1)
    # Each measured coordinate is categorical on a nine-cell ordered grid.
    onehot = np.eye(9, dtype=np.float32)[np.asarray(tracks, dtype=np.int64)]
    return onehot.reshape(len(tracks), -1)


def initialize(kind, rng):
    weights = {}
    def layer(name, n_in, n_out, gain=1.0):
        weights["W" + name] = rng.normal(0, gain / np.sqrt(n_in), (n_in, n_out)).astype(np.float32)
        weights["b" + name] = np.zeros(n_out, dtype=np.float32)
    if kind == "cnn":
        layer("conv", 27, 12, np.sqrt(2))
        layer("hid", 25 * 12, 64, np.sqrt(2))
        layer("out", 64, 2)
    elif kind == "world":
        layer("enc", 54, 80)
        layer("step", 80, 80)
        weights["Wpos"] = rng.normal(0, 0.1, (2, 80)).astype(np.float32)
        layer("out", 80, 2)
    elif kind == "mlp":
        layer("first", 108, 96, np.sqrt(2))
        layer("hid", 96, 64, np.sqrt(2))
        layer("out", 64, 2)
    else:
        raise ValueError(f"Unknown model: {kind}")
    return weights


def forward(kind, w, x):
    if kind == "world":
        states = [np.tanh(x @ w["Wenc"] + w["benc"])]
        values = []
        for step in range(3):
            h = states[-1]
            p = h @ w["Wout"] + w["bout"]
            values.append(p)
            if step < 2:
                states.append(np.tanh(h @ w["Wstep"] + p @ w["Wpos"] + w["bstep"]))
        return np.stack(values, axis=1), (x, states, values)
    if kind == "cnn":
        local = np.maximum(x.reshape(-1, 27) @ w["Wconv"] + w["bconv"], 0)
        first = local.reshape(len(x), -1)
    else:
        first = np.maximum(x @ w["Wfirst"] + w["bfirst"], 0)
    hidden = np.maximum(first @ w["Whid"] + w["bhid"], 0)
    return hidden @ w["Wout"] + w["bout"], (x, first, hidden)


def gradients(kind, w, cache, dy):
    if kind == "world":
        x, states, values = cache
        g = {k: np.zeros_like(v) for k, v in w.items()}
        dnext = np.zeros_like(states[0])
        for i in reversed(range(3)):
            dp = dy[:, i] + dnext @ w["Wpos"].T
            if i < 2:
                g["Wstep"] += states[i].T @ dnext
                g["Wpos"] += values[i].T @ dnext
                g["bstep"] += dnext.sum(axis=0)
            g["Wout"] += states[i].T @ dp
            g["bout"] += dp.sum(axis=0)
            dh = dp @ w["Wout"].T + dnext @ w["Wstep"].T
            dnext = dh * (1.0 - states[i] ** 2)
        g["Wenc"] = x.T @ dnext
        g["benc"] = dnext.sum(axis=0)
        return g
    x, first, hidden = cache
    g = {"Wout": hidden.T @ dy, "bout": dy.sum(axis=0)}
    dh = (dy @ w["Wout"].T) * (hidden > 0)
    g["Whid"] = first.T @ dh
    g["bhid"] = dh.sum(axis=0)
    df = (dh @ w["Whid"].T) * (first > 0)
    if kind == "cnn":
        dc = df.reshape(-1, w["Wconv"].shape[1])
        g["Wconv"] = x.reshape(-1, 27).T @ dc
        g["bconv"] = dc.sum(axis=0)
    else:
        g["Wfirst"] = x.T @ df
        g["bfirst"] = df.sum(axis=0)
    return g


def fit(kind, seed, x, y, epochs=None, batch_size=128):
    rng = np.random.default_rng(seed)
    w = initialize(kind, rng)
    first_moment = {k: np.zeros_like(v) for k, v in w.items()}
    second_moment = {k: np.zeros_like(v) for k, v in w.items()}
    epochs = EPOCHS[kind] if epochs is None else epochs
    y = y.astype(np.float32) / 4 - 1
    step = 0
    # Fixed schedule, independent of calibration and test scores.
    for epoch in range(epochs):
        lr = 0.001 * (0.2 + 0.8 * 0.5 * (1 + np.cos(np.pi * epoch / epochs)))
        ordering = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            rows = ordering[start:start + batch_size]
            out, cache = forward(kind, w, x[rows])
            delta = out - y[rows]
            grad = gradients(kind, w, cache, (2.0 / delta.size) * delta)
            step += 1
            for k in w:
                first_moment[k] *= 0.9
                first_moment[k] += 0.1 * grad[k]
                second_moment[k] *= 0.999
                second_moment[k] += 0.001 * grad[k] ** 2
                mhat = first_moment[k] / (1 - 0.9 ** step)
                vhat = second_moment[k] / (1 - 0.999 ** step)
                w[k] -= lr * mhat / (np.sqrt(vhat) + 1e-8)
    return w


def load_model(path):
    """Return (kind, weights). Loading never executes pickled objects."""
    with np.load(path, allow_pickle=False) as f:
        return str(f["kind"].item()), {k: f[k] for k in f.files if k != "kind"}


def predict(model, visual, telemetry, rollout=False):
    """Return continuous endpoints [N,2] or world rollout [N,3,2] in grid units."""
    kind, w = model
    if rollout and kind != "world":
        raise ValueError("Only the world model generates a rollout.")
    x = features(kind, visual, telemetry)
    with threadpool_limits(limits=1, user_api="blas"):
        predictions = []
        for i in range(0, len(x), 256):
            out, _ = forward(kind, w, x[i:i + 256])
            if kind == "world" and not rollout:
                out = out[:, -1]
            predictions.append(np.clip((out + 1) * 4, 0, 8))
    return np.concatenate(predictions)


def train(args):
    root = Path(args.artifacts)
    weights_path = root / "weights"
    predictions_path = root / "predictions"
    weights_path.mkdir(parents=True, exist_ok=True)
    predictions_path.mkdir(parents=True, exist_ok=True)
    splits = {k: load(k, n) for k, n in SIZES.items()}
    train_set = splits["train"]
    records = []
    for kind in args.models:
        x = features(kind, train_set["visual"], train_set["telemetry"])
        y = train_set["future"] if kind == "world" else train_set["future"][:, -1]
        for seed in args.seeds:
            key = f"{kind}_{seed}"
            path = weights_path / f"{key}.npz"
            if not args.replay:
                with threadpool_limits(limits=1, user_api="blas"):
                    w = fit(kind, seed, x, y)
                np.savez_compressed(path, kind=kind, **w)
            model = load_model(path)
            record = {"model": kind, "seed": seed,
                      "parameters": sum(v.size for v in model[1].values())}
            for split, ds in splits.items():
                if split == "train":
                    continue
                out = predict(model, ds["visual"], ds["telemetry"], rollout=kind == "world")
                predictions = {}
                table_path = predictions_path / f"{split}.npz"
                if table_path.exists():
                    with np.load(table_path, allow_pickle=False) as f:
                        predictions.update({k: f[k] for k in f.files})
                if kind == "world":
                    predictions[f"world_rollout_{seed}"] = out
                    out = out[:, -1, :]
                predictions[key] = out
                tmp = table_path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **predictions)
                tmp.replace(table_path)
                record[split + "_endpoint_rmse"] = float(np.sqrt(np.mean((ds["future"][:, -1] - out)**2)))
            records.append(record)
            print(json.dumps(record), flush=True)
    return records


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--models", choices=KINDS, nargs="+", default=KINDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--replay", action="store_true", help="Regenerate predictions from saved weights.")
    train(ap.parse_args())
