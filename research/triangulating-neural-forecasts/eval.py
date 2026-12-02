"""Calibration, physics reference, per-episode bootstraps and held-out response tests."""
import argparse
import csv
import gzip
import io
import itertools
import json
from pathlib import Path

import numpy as np

from data import MAX_COORD, RELIABLE, SHIFTED_WEAK, WEAK, intervene, load
from models import SEEDS, SIZES, features, forward, load_model, predict

AXES = ("x", "y")
EDITS = tuple(itertools.product((0, 1), (-1, 1)))
STATES = np.array(list(itertools.product(range(9), (-1, 1))))
wave = STATES[:, :1] + STATES[:, 1:] * np.arange(6)
PATHS = MAX_COORD - np.abs(wave % (2 * MAX_COORD) - MAX_COORD)
BASE_SEED = 86039


def emission(law):
    """P(observed coordinate | true coordinate), including clipped edge mass."""
    matrix = np.zeros((9, 9))
    for truth in range(9):
        for k, probability in enumerate(law):
            obs = np.clip(truth + k - len(law) // 2, 0, 8)
            matrix[truth, obs] += probability
    return matrix


def posterior(batch, streams, weak=WEAK, contamination=0.0):
    """Equal priors on 18 physical states per axis, axes independent."""
    post = []
    for axis in range(2):
        likelihood = np.ones((len(batch[streams[0]]), len(STATES)))
        for stream in streams:
            reliable = (stream == "visual") == (axis == 0)
            matrix = emission(RELIABLE if reliable else weak)
            matrix = (1 - contamination) * matrix + contamination / 9
            for t in range(3):
                obs = batch[stream][:, None, t, axis]
                likelihood *= matrix[PATHS[:, t], obs]
        z = likelihood.sum(axis=1, keepdims=True)
        if np.any(z == 0):
            raise ValueError("Observation has zero likelihood under the supplied sensor law.")
        post.append(likelihood / z)
    return np.stack(post, axis=1)


def fit_simplex(p, y):
    """Least squares with nonnegative coefficients summing to one, tiny K via faces."""
    n_members = p.shape[-1]
    x = np.asarray(p, dtype=np.float64).reshape(-1, n_members)
    y = y.reshape(-1)
    best_loss, best = np.inf, None
    for k in range(1, n_members + 1):
        for active in itertools.combinations(range(n_members), k):
            sub = x[:, active]
            alpha = np.linalg.lstsq(sub[:, :-1] - sub[:, -1:], y - sub[:, -1], rcond=None)[0]
            weights = np.r_[alpha, 1 - alpha.sum()]
            if weights.min() < -1e-9:
                continue
            w = np.zeros(n_members)
            w[list(active)] = np.maximum(weights, 0)
            w /= w.sum()
            loss = np.mean((x @ w - y) ** 2)
            if loss < best_loss:
                best_loss, best = loss, w
    return best


def fit_weights(p, y, separate=True):
    if separate:
        return np.stack([fit_simplex(p[:, i], y[:, i]) for i in range(2)])
    return np.tile(fit_simplex(p, y), (2, 1))


def blend(members, weights):
    return (np.stack(members, axis=-1) * weights).sum(axis=-1)


def losses(pred, target):
    return np.mean((pred - target) ** 2, axis=1)


def metric(p, y):
    axis_mse = ((p - y) ** 2).mean(axis=0)
    return {
        "n": len(y), "mse": float(axis_mse.mean()), "rmse": float(np.sqrt(axis_mse.mean())),
        "mse_xy": axis_mse.tolist(),
        "mae_xy": np.abs(p - y).mean(axis=0).tolist(),
        "within_one_cell_euclidean": float((np.linalg.norm(p-y, axis=1) <= 1).mean()),
    }


class Bootstrap:
    """Hold fitted models/calibration fixed; resample paired independent test episodes."""
    def __init__(self, n, seed, reps=2000):
        rng = np.random.default_rng(seed)
        self.w = np.empty((reps, n), dtype=np.float64)
        for i in range(reps):
            self.w[i] = np.bincount(rng.integers(n, size=n), minlength=n) / n

    def mean(self, data):
        data = np.asarray(data, dtype=np.float64)
        lo, hi = np.quantile(self.w @ data, [0.025, 0.975])
        return {"estimate": float(data.mean()), "lo": float(lo), "hi": float(hi)}

    def skill(self, candidate, baseline):
        numer, denom = self.w @ candidate, self.w @ baseline
        if np.any(denom <= 0):
            raise ValueError("Undefined response skill for zero-variance baseline.")
        ci = np.quantile(1 - numer / denom, [0.025, 0.975])
        return {"estimate": float(1 - candidate.mean() / baseline.mean()),
                "lo": float(ci[0]), "hi": float(ci[1])}


def case_dump(path, columns):
    keys = list(columns)
    # Fix the gzip header timestamp to keep rerun artifacts comparable by hash.
    with gzip.GzipFile(str(path), "wb", mtime=0) as raw, io.TextIOWrapper(raw, newline="") as fp:
        w = csv.writer(fp)
        w.writerow(keys)
        for row in zip(*[columns[k] for k in keys]):
            w.writerow([format(x, ".9g") if isinstance(x, (float, np.floating)) else x for x in row])


def score_forecasts(batches, preds, output, text=None, suffix="", controls=None):
    """Fit each mixture on matched calibration rows; compare on identical test rows."""
    if text is not None:
        preds = {s: {**{k: v[:len(text[s])] for k, v in pp.items()}, "text": text[s]} for s, pp in preds.items()}
    n_by_split = {s: len(pp["cnn_11"]) for s, pp in preds.items()}
    truth = {s: b["future"][:n_by_split[s], -1].astype(float) for s, b in batches.items()}
    members = {s: {k: v.astype(float) for k, v in pp.items() if v.ndim == 2} for s, pp in preds.items()}
    if controls is not None:
        for s, pp in members.items():
            for k, pred in controls[s].items():
                if pred.shape != (n_by_split[s], 2):
                    raise ValueError(f"Mismatched text control rows: {k}, {s}.")
                pp[k] = pred
    c = members["cal"]
    fitlog = {}
    def add_blend(name, keys, mode="axis"):
        if mode == "equal":
            weights = np.full((2, len(keys)), 1 / len(keys))
        else:
            weights = fit_weights(np.stack([c[k] for k in keys], axis=-1), truth["cal"], mode == "axis")
        fitlog[name] = {"members": keys, "weights_xy": weights.tolist()}
        for pp in members.values():
            pp[name] = blend([pp[k] for k in keys], weights)
    keys = ["cnn_11", "world_11"]
    for mode in ["equal", "scalar", "axis"]:
        add_blend("cnn_world_" + mode, keys, mode)
    for seed in SEEDS[1:]:
        add_blend("cnn_world_axis_" + str(seed), [f"cnn_{seed}", f"world_{seed}"])
    for kind in ["cnn", "world", "mlp"]:
        add_blend(kind + "_seed_mean", [f"{kind}_{seed}" for seed in SEEDS], "equal")
    best_seed11 = min(keys, key=lambda k: np.mean(losses(c[k], truth["cal"])))
    if text is not None:
        for subset, group in [(["world_11", "text"], "world_text"), (["cnn_11", "text"], "cnn_text"),
                              (keys + ["text"], "cnn_world_text")]:
            add_blend(group + "_axis", subset)
        best_with_text = min(keys + ["text"], key=lambda k: np.mean(losses(c[k], truth["cal"])))
        if controls is not None:
            for k in controls["cal"]:
                add_blend("cnn_world_" + k + "_axis", keys + [k])
    scores, contrasts, rollouts, broken_pairs = {}, {}, {}, {}
    for s, b in batches.items():
        n = n_by_split[s]
        pp, y = members[s], truth[s]
        sensor_inputs = {k: b[k][:n] for k in ("visual", "telemetry")}
        weak = SHIFTED_WEAK if s == "shift" else WEAK
        for stream_list, tag in [(("visual",), "visual"), (("telemetry",), "telemetry"),
                                 (("visual", "telemetry"), "both")]:
            pp["oracle_" + tag] = posterior(sensor_inputs, stream_list, weak) @ PATHS[:, -1].astype(float)
        scores[s] = {k: metric(v, y) for k, v in pp.items()}
        world_path = preds[s]["world_rollout_11"]
        rollouts[s] = [metric(world_path[:, t], b["future"][:n, t]) for t in range(3)]
        if s == "cal":
            continue
        boot = Bootstrap(n, BASE_SEED + (s == "shift"))
        names = [(k, "cnn_world_axis") for k in [best_seed11, "cnn_world_equal", "cnn_world_scalar",
                 "mlp_11", "cnn_seed_mean", "world_seed_mean", "mlp_seed_mean", "oracle_both"]]
        if text is not None:
            names.extend([(x, "cnn_world_text_axis") for x in
                [best_with_text, "cnn_world_axis", "world_text_axis", "cnn_text_axis", "mlp_11"]])
            names.extend([(x, "world_text_axis") for x in ["world_11", "text"]])
            if controls is not None:
                for k in controls["cal"]:
                    names.append(("cnn_world_"+k+"_axis", "cnn_world_text_axis"))
        contrasts[s] = {a + "_minus_" + z: boot.mean(losses(pp[a], y) - losses(pp[z], y)) for a, z in names}
        # Fixed sham: preserve each sensor's marginal forecasts, break scene identity.
        # A random circular offset guarantees no case retains its matching visual row.
        rng = np.random.default_rng(BASE_SEED + 7 + (s == "shift"))
        offset = int(rng.integers(1, n)) if n > 1 else 0
        order = (np.arange(n) + offset) % n
        frozen = np.asarray(fitlog["cnn_world_axis"]["weights_xy"])
        paired_sham = blend([pp["cnn_11"][order], pp["world_11"]], frozen)
        broken_pairs[s] = {"offset": offset, "mse": metric(paired_sham, y)["mse"],
                           "sham_minus_matched": boot.mean(losses(paired_sham,y)-losses(pp["cnn_world_axis"],y))}
        cols = {"episode": np.arange(n), "target_x": y[:, 0], "target_y": y[:, 1]}
        for k, p in pp.items():
            for dim, axis in enumerate(AXES):
                cols[k + "_" + axis] = p[:, dim]
        case_dump(output / f"per_case_{s}{suffix}.csv.gz", cols)
    return {"n": n_by_split, "bootstrap_replicates": 2000, "best_single_cal": best_seed11,
            "best_single_cal_with_text": best_with_text if text is not None else None,
            "weights": fitlog, "scores": scores, "paired_mse_gain": contrasts,
            "world_11_rollout": rollouts, "broken_pair_control": broken_pairs}


def probe_features(batch, stream):
    # Fixed nominal law on both splits, with uniform contamination for physically
    # impossible edited tracks. No tuning or simulator targets enter the readout.
    p = posterior(batch, (stream,), contamination=0.01)
    return np.column_stack((np.ones(len(p)), p.reshape(len(p), -1)))


def raw_features(batch, stream):
    tracks = batch[stream]
    coded = np.eye(9)[tracks].reshape(len(tracks), -1)
    return np.column_stack((np.ones(len(tracks)), coded))


def fit_probe(x, output):
    penalty = np.eye(x.shape[1]) * 0.1
    penalty[0, 0] = 0
    return np.linalg.solve(x.T @ x + penalty, x.T @ output)


def last_hidden(model, batch):
    kind, weights = model
    obs = features(kind, batch["visual"], batch["telemetry"])
    chunks = []
    for i in range(0, len(obs), 256):
        _, cache = forward(kind, weights, obs[i:i+256])
        chunks.append(cache[-1] if kind == "cnn" else cache[1][-1])
    return np.concatenate(chunks).astype(float)


def head_terms(model, hidden):
    _, weights = model
    units = 4 * hidden[:,:,None] * weights["Wout"][None,:,:].astype(float)
    bias = 4 + 4 * weights["bout"].astype(float)
    raw = units.sum(axis=1) + bias
    return units, bias, np.clip(raw, 0, 8) - raw


def describe_units(terms, n=5):
    rows = []
    for j in range(2):
        order = np.argsort(-np.abs(terms[:,j]), kind="stable")
        rows.append({"top": [{"unit": int(i), "contribution": float(terms[i,j])} for i in order[:n]],
                     "remaining_sum": float(terms[order[n:],j].sum())})
    return rows


def response_eval(batches, preds, artdir, outdir):
    results, examples, coef_out = {}, {}, {}
    for model_id, stream in [("cnn_11", "visual"), ("world_11", "telemetry")]:
        model = load_model(artdir / "weights" / f"{model_id}.npz")
        beta = fit_probe(probe_features(batches["cal"], stream), preds["cal"][model_id])
        raw_beta = fit_probe(raw_features(batches["cal"], stream), preds["cal"][model_id])
        coef_out[model_id + "_raw"] = raw_beta
        coef_out[model_id] = beta
        results[model_id] = {}
        for s in ("test", "shift"):
            b, original = batches[s], preds[s][model_id].astype(float)
            n = len(original)
            x = probe_features(b, stream)
            raw_x = raw_features(b, stream)
            base_physics = x[:,1:].reshape(n, 2, -1) @ PATHS[:,-1].astype(float)
            h = last_hidden(model, b)
            units, bias, clip = head_terms(model, h)
            base_max_error = float(np.max(np.abs(units.sum(axis=1) + bias + clip - original)))
            delta_max_error = 0.0
            trace_example = {}
            actual_edits, probe_edits, raw_edits, physics_edits = [], [], [], []
            for axis, delta in EDITS:
                edited = intervene(b, stream, axis, delta)
                new = predict(model, edited["visual"], edited["telemetry"]).astype(float)
                actual_edits.append(new - original)
                edit_features = probe_features(edited, stream)
                probe_edits.append((edit_features - x) @ beta)
                raw_edits.append((raw_features(edited, stream) - raw_x) @ raw_beta)
                physics_edits.append(edit_features[:,1:].reshape(n, 2, -1) @ PATHS[:,-1] - base_physics)
                eu, _, ec = head_terms(model, last_hidden(model, edited))
                ud = eu - units
                cd = ec - clip
                error = np.max(np.abs(ud.sum(axis=1) + cd - actual_edits[-1]))
                delta_max_error = max(delta_max_error, float(error))
                if axis == 0 and delta == 1:
                    trace_example = {"last_hidden_width": h.shape[1], "bias_xy": bias.tolist(),
                                     "clip_xy": clip[0].tolist(), "clip_delta_xy": cd[0].tolist(),
                                     "original_units_xy": describe_units(units[0]),
                                     "delta_units_xy": describe_units(ud[0])}
            # Shape (episode, edit, output axis). Cases cluster four edits.
            actual, estimated = np.stack(actual_edits, axis=1), np.stack(probe_edits, axis=1)
            rng = np.random.default_rng(BASE_SEED + 3 + (s == "shift"))
            shuffled = np.empty_like(estimated)
            for e in range(len(EDITS)):
                shuffled[:, e] = estimated[rng.permutation(n), e]
            mse = lambda v: (v ** 2).mean(axis=(1, 2))
            pred_loss, zero_loss, shuffle_loss = mse(actual-estimated), mse(actual), mse(actual-shuffled)
            raw_loss = mse(actual - np.stack(raw_edits, axis=1))
            physics_loss = mse(actual - np.stack(physics_edits, axis=1))
            boot = Bootstrap(n, BASE_SEED + (s == "shift"))
            active = np.stack([np.abs(actual[:, j, axis]) >= .25 for j,(axis, _) in enumerate(EDITS)], axis=1)
            agreement = np.stack([np.sign(actual[:, j, axis]) == np.sign(estimated[:, j, axis])
                                  for j,(axis, _) in enumerate(EDITS)], axis=1)
            stat = {"n_episodes": n, "edits_per_episode": len(EDITS), "response_mse": boot.mean(pred_loss),
                    "zero_mse": boot.mean(zero_loss), "shuffled_mse": boot.mean(shuffle_loss),
                    "skill_vs_zero": boot.skill(pred_loss, zero_loss),
                    "gain_vs_shuffled": boot.mean(shuffle_loss - pred_loss),
                    "raw_ridge_mse": boot.mean(raw_loss), "gain_vs_raw_ridge": boot.mean(raw_loss-pred_loss),
                    "untrained_physics_mse": boot.mean(physics_loss),
                    "gain_vs_untrained_physics": boot.mean(physics_loss-pred_loss),
                    "head_max_abs_original_residual": base_max_error,
                    "head_max_abs_delta_residual": delta_max_error,
                    "direction_fraction_active": float(active.mean()),
                    "sign_accuracy_when_active": float(agreement[active].mean()),
                    "baseline_output_mse": metric(x @ beta, original)["mse"]}
            results[model_id][s] = stat
            # Fixed, label-independent example. Save every edit for separate review.
            example = {"episode": 0, "edit": "shift x by +1", "input": b[stream][0].tolist(),
                       "original_answer": original[0].tolist(), "actual_delta": actual[0,1].tolist(),
                       "predicted_delta": estimated[0,1].tolist(), "final_head_trace": trace_example}
            examples[model_id + "_" + s] = example
            cols = {"episode": np.repeat(np.arange(n), len(EDITS)),
                    "edit_axis": np.tile([AXES[ax] for ax,_ in EDITS], n),
                    "edit_delta": np.tile([dx for _,dx in EDITS], n)}
            for i, name in enumerate(AXES):
                for arr, tag in [(actual, "actual"), (estimated, "probe"), (shuffled, "shuffled"),
                                 (np.stack(raw_edits, axis=1), "raw_probe"),
                                 (np.stack(physics_edits, axis=1), "physics")]:
                    cols[tag + "_" + name] = arr[:,:,i].ravel()
            case_dump(outdir / f"response_{model_id}_{s}.csv.gz", cols)
    np.savez_compressed(outdir / "probe_coefficients.npz", **coef_out)
    return {"scores": results, "examples": examples, "probe_ridge": 0.1,
            "emission_uniform_contamination": 0.01}


def evaluate(root, textpath=None, controlpath=None):
    root = Path(root)
    output = root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    batches = {s: load(s, SIZES[s]) for s in ("cal", "test", "shift")}
    preds = {}
    for s in batches:
        with np.load(root / "predictions" / f"{s}.npz", allow_pickle=False) as f:
            preds[s] = {k: f[k] for k in f.files}
    summary = {"core": score_forecasts(batches, preds, output),
               "response": response_eval(batches, preds, root, output)}
    if textpath is not None:
        with np.load(textpath, allow_pickle=False) as f:
            text = {s: f[s] for s in batches}
        for s, p in text.items():
            if p.ndim != 2 or p.shape[1] != 2 or not 1 <= len(p) <= SIZES[s] or not np.isfinite(p).all():
                raise ValueError(f"Invalid text episode predictions for {s}.")
        controls = None
        if controlpath is not None:
            with np.load(controlpath, allow_pickle=False) as f:
                controls = {s: {k[len(s)+1:]: f[k] for k in f if k.startswith(s+"_")} for s in batches}
        summary["with_text"] = score_forecasts(batches, preds, output, text, "_text", controls)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--text-predictions", help="NPZ with cal/test/shift leading matched episode predictions.")
    parser.add_argument("--text-controls", help="Optional NPZ of same-telemetry replacements keyed SPLIT_METHOD.")
    args = parser.parse_args()
    if args.text_controls and not args.text_predictions:
        parser.error("--text-controls requires --text-predictions")
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        evaluate(args.artifacts, args.text_predictions, args.text_controls)
