"""Post-hoc matched-label comparators for the five-checkpoint spatial panel.

Run from repo root: python extensions/equal_information.py.
"""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import SHIFTED_WEAK, WEAK, load
from eval import Bootstrap, PATHS, blend, fit_weights, losses, metric, posterior
from models import EPOCHS, features, fit, predict
from text_probe import ALPHA, TRACKS, predict as lookup_predict, ridge_lut, track_ids

SIZES = {"train": 256, "cal": 96, "test": 128, "shift": 128}
STREAMS = ("visual", "telemetry")


def run():
    output = Path(__file__).resolve().parents[1] / "artifacts" / "foundation"
    datasets = {s: load(s, n) for s, n in SIZES.items()}
    train = datasets.pop("train")
    ytrain = train["future"][:, -1]
    y = {s: b["future"][:, -1] for s, b in datasets.items()}
    joint_inputs = features("mlp", train["visual"], train["telemetry"])
    weights = fit("mlp", 11, joint_inputs, ytrain)
    np.savez_compressed(output / "equal_information_mlp_11.npz", kind="mlp", **weights)
    with np.load(output / "five_model_predictions.npz", allow_pickle=False) as panel:
        records = {s: {"five_checkpoints": panel[s+"_all_five"]} for s in datasets}
    for s, b in datasets.items():
        records[s]["joint_mlp"] = predict(("mlp", weights), b["visual"], b["telemetry"])
        law = SHIFTED_WEAK if s == "shift" else WEAK
        records[s]["known_law_oracle"] = posterior(b, STREAMS, weak=law) @ PATHS[:, -1]

    # The exact lookup matches the pretraining panel's way of encoding one axis.
    # A fixed Gaussian smoother shares labels across neighboring three-cell tracks.
    triplets = np.asarray(TRACKS, dtype=float)
    sqdist = np.sum((triplets[:, None, :] - triplets[None, :, :]) ** 2, axis=2)
    kernels = {"exact_lookup": np.eye(len(triplets)), "smooth_lookup": np.exp(-sqdist / 2)}
    luts, fusion = {}, {}
    for variant, kernel in kernels.items():
        keys = []
        for stream in STREAMS:
            key = variant + "_" + stream
            keys.append(key)
            luts[key] = ridge_lut(kernel, track_ids(train[stream]), ytrain)
            for s, b in datasets.items():
                records[s][key] = lookup_predict(b[stream], luts[key])
        stack = np.stack([records["cal"][k] for k in keys], axis=-1)
        coef = fit_weights(stack, y["cal"])
        fusion[variant] = {"members": keys, "weights_xy": coef.tolist()}
        for rec in records.values():
            rec[variant] = blend([rec[k] for k in keys], coef)

    scores, intervals = {}, {}
    for s, rec in records.items():
        scores[s] = {k: metric(p, y[s]) for k, p in rec.items()}
        if s == "cal":
            continue
        boot = Bootstrap(len(y[s]), 3151 + (s=="shift"))
        five_loss = losses(rec["five_checkpoints"], y[s])
        intervals[s] = {k: boot.mean(losses(rec[k], y[s]) - five_loss)
                        for k in ("joint_mlp", "exact_lookup", "smooth_lookup", "known_law_oracle")}
    np.savez_compressed(output / "equal_information_predictions.npz",
                        **{s+"_target": endpoint for s, endpoint in y.items()},
                        **{s+"_"+k: v for s, rec in records.items() for k, v in rec.items()})
    np.savez_compressed(output / "equal_information_luts.npz", **luts)
    result = {
        "design": "Post-hoc equal-information controls on leading rows of the frozen five-checkpoint panel.",
        "rows": SIZES, "subset": "first n public episodes in unchanged split order",
        "mlp": {"architecture": "core concatenated categorical 108-96-64-2 joint-input MLP",
                "seed": 11, "epochs": EPOCHS["mlp"], "minibatch": 128,
                "other_settings": "core fixed schedule unchanged; training on 256 rows yields only 112 updates"},
        "lookup": {"input": "Separate per-axis three-cell tracks for each observed stream. Visual coordinates are the unique lit pixels.",
                   "alpha": ALPHA, "smooth_length_cells": 1.0,
                   "smooth_kernel": "exp(-sum over time of squared position differences / 2)",
                   "exact_kernel": "Identity over 729 track IDs per axis.",
                   "fit": "Four scalar readouts per variant, same 256 endpoint labels; axis-specific convex weights learned on 96 calibration episodes."},
        "oracle": "Known simulator and split-specific emission laws, exact joint observation posterior mean.",
        "bootstrap": "2,000 paired episode draws, fixed trained predictors and calibration. Positive comparator-minus-panel favors five checkpoints.",
        "fusion": fusion, "scores": scores, "comparator_minus_panel_mse": intervals}
    (output / "equal_information.json").write_text(json.dumps(result, indent=2)+"\n")
    for s in ("test","shift"):
        print(s, {k:round(v["mse"],5) for k,v in scores[s].items()})
        print(s, intervals[s])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
