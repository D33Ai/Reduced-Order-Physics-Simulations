"""Measure how well three coordinates in hidden space reconstruct a frozen model's endpoint.

Run from the study directory after models.py. Requirements match the model training script.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import load
from models import KINDS, SEEDS, SIZES, features, forward, load_model


RIDGE = 1e-6  # Multiplier on n for standardized, centered columns.
DRAWS = 32
BOOTSTRAPS = 1000
RNG_SEED = 80317
MIN_ANCHOR_COUNT = 16


def activations(model, scene):
    """Extract the last hidden state and actual emitted, clipped endpoints."""
    kind, weights = model
    inputs = features(kind, scene["visual"], scene["telemetry"])
    states, endpoints = [], []
    for start in range(0, len(inputs), 256):
        output, cache = forward(kind, weights, inputs[start:start + 256])
        if kind == "world":
            hidden, output = cache[1][-1], output[:, -1]
        else:
            hidden = cache[2]
        states.append(hidden)
        endpoints.append(np.clip((output + 1) * 4, 0, 8))
    return np.vstack(states).astype(float), np.vstack(endpoints).astype(float)


def prototypes(hidden, answer):
    """Quartiles of model output are *not* used. The midpoint of the physical grid is fixed."""
    group = 2 * (answer[:, 0] >= 4) + (answer[:, 1] >= 4)
    counts = np.bincount(group, minlength=4)
    if counts.min() < MIN_ANCHOR_COUNT:
        raise ValueError(f"At least {MIN_ANCHOR_COUNT} anchor examples required for each quadrant: {counts}")
    return np.array([hidden[group == idx].mean(axis=0) for idx in range(4)]), counts


def relative_distance(hidden, anchors):
    """Compute ||h-a_j||² - ||h-a_0||² for j=1,2,3 through its affine identity."""
    norms = np.sum(anchors ** 2, axis=1)
    return norms[1:] - norms[0] - 2 * hidden @ (anchors[1:] - anchors[0]).T


def fit_readout(x, y):
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-10] = 1
    z = (x - xm) / sd
    gram = z.T @ z + len(z) * RIDGE * np.eye(z.shape[1])
    weights = np.linalg.solve(gram, z.T @ (y - ym)) / sd[:, None]
    return weights, ym - xm @ weights


def score(errors, target):
    """errors is per-episode squared error averaged over x and y, measured in grid units²."""
    mse = np.mean(errors)
    variance = np.mean((target - target.mean(axis=0)) ** 2)
    return {"mse": float(mse), "r2": float(1 - mse / variance)}


def errors_from_readout(readout, x, actual):
    w, b = readout
    # The probe is linear and has no clipping. The real model output being explained is clipped.
    return np.mean((x @ w + b - actual) ** 2, axis=1)


def cka_geometry(hidden, physical, permutations):
    """Biased linear CKA with identical-case correspondence randomized for the null."""
    h = hidden - hidden.mean(axis=0)
    p = physical.astype(float) - physical.mean(axis=0)
    denom = np.linalg.norm(h.T @ h) * np.linalg.norm(p.T @ p)
    def alignment(state):
        return float(np.sum((h.T @ state) ** 2) / denom)
    obs = alignment(p)
    null = np.array([alignment(p[order]) for order in permutations])
    return {"cka": obs, "permuted_mean": float(null.mean()), "permuted_max": float(null.max()),
            "permutation_p_one_sided": float((1 + np.sum(null >= obs)) / (1 + len(null)))}


def analyze(model, scenes, seed, prediction_tables):
    kind, weights = model
    states = {split: activations(model, scene) for split, scene in scenes.items()}
    for split, (_, y) in states.items():
        # Tie the explained response to the predictions used by the collective study.
        np.testing.assert_allclose(y, prediction_tables[split][f"{kind}_{seed}"], rtol=0, atol=2e-5)
    cal, y_cal = states["cal"]
    mid = len(cal) // 2
    anchor_pool, probe_pool = cal[:mid], cal[mid:]
    targets = y_cal[mid:]
    anchors, counts = prototypes(anchor_pool, y_cal[:mid])
    probe_features = relative_distance(probe_pool, anchors)
    anchor_readout = fit_readout(probe_features, targets)
    wide_readout = fit_readout(probe_pool, targets)
    rng = np.random.default_rng(RNG_SEED)
    random_anchors = [anchor_pool[rng.choice(mid, size=4, replace=False)] for _ in range(DRAWS)]
    # A three-coordinate unsupervised competitor can exploit dominant variation.
    _, _, pca_axes = np.linalg.svd(anchor_pool - anchor_pool.mean(axis=0), full_matrices=False)
    pca_axes = pca_axes[:3].T
    pca_readout = fit_readout(probe_pool @ pca_axes, targets)
    # Equal-count group means distinguish label-informed averaging from pooling alone.
    cuts = np.cumsum(counts)[:-1]
    balanced_anchors = [np.array([g.mean(axis=0) for g in np.split(anchor_pool[rng.permutation(mid)], cuts)])
                        for _ in range(DRAWS)]
    balanced_readouts = [fit_readout(relative_distance(probe_pool, a), targets) for a in balanced_anchors]
    random_readouts = [fit_readout(relative_distance(probe_pool, a), targets) for a in random_anchors]
    shuffled_readouts = [fit_readout(relative_distance(probe_pool, anchors), targets[rng.permutation(len(targets))])
                         for _ in range(DRAWS)]
    # Orthogonal projection onto the span of the same three anchor differences.
    _, singular, right = np.linalg.svd(anchors[1:] - anchors[0], full_matrices=False)
    basis = right[singular > singular[0] * 1e-10]
    w = weights["Wout"].astype(float)
    b = weights["bout"].astype(float)
    hmean = probe_pool.mean(axis=0)
    result = {
        "hidden_width": int(w.shape[0]), "anchor_counts": counts.tolist(),
        "anchor_difference_rank": int(len(basis)),
        "squared_head_weight_fraction_in_anchor_span": float(np.sum((basis @ w) ** 2) / np.sum(w ** 2)),
        "splits": {},
    }
    for split in ("test", "shift"):
        hidden, actual = states[split]
        coord = relative_distance(hidden, anchors)
        main_errors = errors_from_readout(anchor_readout, coord, actual)
        random_errors = np.array([errors_from_readout(wb, relative_distance(hidden, a), actual)
                                  for a, wb in zip(random_anchors, random_readouts)])
        balanced_errors = np.array([errors_from_readout(wb, relative_distance(hidden, a), actual)
                                    for a, wb in zip(balanced_anchors, balanced_readouts)])
        shuffled_errors = np.array([errors_from_readout(wb, coord, actual) for wb in shuffled_readouts])
        center = hidden - hmean
        projected = (center @ basis.T) @ basis
        # Synthetic hidden-state replacements. The unmodified trained affine head and clip are reused.
        kept = np.clip(((hmean + projected) @ w + b + 1) * 4, 0, 8)
        removed = np.clip(((hidden - projected) @ w + b + 1) * 4, 0, 8)
        direct = np.clip((hidden @ w + b + 1) * 4, 0, 8)
        if np.max(np.abs(direct - actual)) > 2e-5:
            raise AssertionError("Trained output head does not reproduce predictions")
        mean_errors = np.mean((targets.mean(axis=0) - actual) ** 2, axis=1)
        random_r2 = [score(errors, actual)["r2"] for errors in random_errors]
        delta = random_errors.mean(axis=0) - main_errors
        boot_rng = np.random.default_rng(RNG_SEED + (1 if split == "test" else 2))
        boot = [delta[boot_rng.integers(len(delta), size=len(delta))].mean() for _ in range(BOOTSTRAPS)]
        permutations = [rng.permutation(len(actual)) for _ in range(DRAWS)]
        # A fixed case illustrates how the fitted three-coordinate surrogate gets a single answer.
        # Its contributions are relative to feature means, and depend on the anchor convention.
        case = 0
        contributions = (coord[case] - probe_features.mean(axis=0))[:, None] * anchor_readout[0]
        baseline = targets.mean(axis=0)
        estimated = baseline + contributions.sum(axis=0)
        np.testing.assert_allclose(estimated, coord[case] @ anchor_readout[0] + anchor_readout[1])
        result["splits"][split] = {
            "n": len(actual), "anchor_probe": score(main_errors, actual),
            "fixed_episode_zero": {
                "episode_index": case, "observed_visual_xy": scenes[split]["visual"][case].tolist(),
                "observed_telemetry_xy": scenes[split]["telemetry"][case].tolist(),
                "true_endpoint": scenes[split]["future"][case, -1].tolist(),
                "trained_model_endpoint": actual[case].tolist(), "probe_baseline_xy": baseline.tolist(),
                "feature_contributions_xy": contributions.tolist(), "probe_endpoint": estimated.tolist(),
                "model_minus_probe_xy": (actual[case] - estimated).tolist(),
            },
            "random_exemplar_probes_mean": score(random_errors.mean(axis=0), actual),
            "random_exemplar_probe_r2_range": [float(np.min(random_r2)), float(np.max(random_r2))],
            "shuffled_readout_targets_probes_mean": score(shuffled_errors.mean(axis=0), actual),
            "equal_count_random_group_means_probe": score(balanced_errors.mean(axis=0), actual),
            "pca3_ridge": score(errors_from_readout(pca_readout, hidden @ pca_axes, actual), actual),
            "calibration_mean": score(mean_errors, actual),
            "wide_ridge": score(errors_from_readout(wide_readout, hidden, actual), actual),
            "exact_head_max_abs_error": float(np.max(np.abs(direct - actual))),
            "trained_head_keep_anchor_span": score(np.mean((kept - actual) ** 2, axis=1), actual),
            "trained_head_remove_anchor_span": score(np.mean((removed - actual) ** 2, axis=1), actual),
            "mean_random_mse_minus_anchor_mse": float(delta.mean()),
            "paired_episode_bootstrap_ci95_for_fixed_probes": np.quantile(boot, [0.025, 0.975]).tolist(),
            "state_alignment_to_physical_endpoint": cka_geometry(hidden, scenes[split]["future"][:, -1], permutations),
        }
    return result


def run(artifacts, output, models=KINDS, seeds=SEEDS):
    scenes = {split: load(split, SIZES[split]) for split in ("cal", "test", "shift")}
    tables = {}
    for split in scenes:
        with np.load(artifacts / "predictions" / f"{split}.npz", allow_pickle=False) as data:
            tables[split] = {k: data[k] for k in data.files if k.split("_")[0] in models}
    result = {
        "protocol": {
            "estimand": "Recovery of each frozen net's clipped continuous x,y output, without physical labels.",
            "split_sizes": {name: len(ds["future"]) for name, ds in scenes.items()},
            "anchor_construction": "First calibration half only. Four means of hidden states grouped by emitted coordinates <4 versus >=4 in x,y, ordered low-low, low-high, high-low, high-high.",
            "min_cases_per_anchor": MIN_ANCHOR_COUNT,
            "readout_fit": "Second calibration half only. Three squared-distance differences, standardized on fit cases. Linear ridge without output clipping.",
            "fixed_episode": "Index zero on each evaluation split, selected independently of outcomes. Add three centered probe contributions (low-high, high-low, high-high vs low-low reference) to the fit-set mean answer. Signs and values explain the fitted surrogate in this basis and cannot be assigned unique causal significance.",
            "ridge_n_multiplier": RIDGE,
            "r2": "1 - total two-axis squared error / two-axis sum of squares about each evaluation-split target mean.",
            "mse": "Mean grid-coordinate squared error across episodes and both components.",
            "random_control": "Four random distinct calibration hidden exemplars per draw; same feature width and fitted readout. Scores averaged over draws, predictions are not ensembled.",
            "equal_count_control": "Shuffle anchor-pool rows into groups of the observed quadrant sizes, take group means and fit the same three-coordinate readout; average scores over independent draws.",
            "pca3_control": "Fit the top three unsupervised principal components on the anchor pool, then train the same ridge on the readout-fit half.",
            "shuffled_control": "Hold target-aware anchors fixed; permute the correspondence of readout-fit cases to the emitted answers.",
            "geometry_identity": "Three squared-distance differences are affine projections along the anchor-difference directions; the four labeled prototypes select a supervised subspace.",
            "head_replacements": "Centered at readout-fit hidden mean. Retain or remove the orthogonal projection onto the anchor-difference span before applying the original affine head and clip. These may be off-manifold states.",
            "cka": "Linear CKA between final hidden vectors and true physical endpoints, with row-permutation null, descriptive only.",
            "draws": DRAWS, "control_seed": RNG_SEED, "paired_bootstrap_draws": BOOTSTRAPS,
            "interval_scope": "Paired episode resampling conditional on fitted probes, one trained checkpoint, and fixed random control draws.",
        }, "checkpoints": {},
    }
    with threadpool_limits(limits=1, user_api="blas"):
        for kind in models:
            for seed in seeds:
                model = load_model(artifacts / "weights" / f"{kind}_{seed}.npz")
                result["checkpoints"][f"{kind}_{seed}"] = analyze(model, scenes, seed, tables)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/geometry.json"))
    parser.add_argument("--models", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    run(args.artifacts, args.output, args.models, args.seeds)
