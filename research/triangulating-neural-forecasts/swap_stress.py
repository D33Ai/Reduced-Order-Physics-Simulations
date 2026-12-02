"""Post-hoc stress: exchange the two streams on the original IID test episodes."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import RELIABLE, WEAK, load
from eval import BASE_SEED, PATHS, Bootstrap, blend, emission, losses, metric, posterior
from models import SIZES, load_model, predict


def nominal_support(batch):
    """Find episodes where the nominal (unswapped) joint model gives positive mass."""
    result = np.ones(len(batch["visual"]), dtype=bool)
    for axis in (0, 1):
        possible = np.ones((len(result), len(PATHS)), dtype=bool)
        for stream in ("visual", "telemetry"):
            reliable = (stream == "visual") == (axis == 0)
            emit = emission(RELIABLE if reliable else WEAK)
            for t in range(3):
                possible &= emit[PATHS[:,t],batch[stream][:,None,t,axis]] > 0
        result &= possible.any(axis=1)
    return result


def run(artdir, lutpath=None):
    summary = json.loads((artdir / "evaluation" / "summary.json").read_text())
    b = load("test", SIZES["test"])
    swapped = {**b, "visual": b["telemetry"], "telemetry": b["visual"]}
    y = b["future"][:, -1]
    out = {}
    for name in ("cnn_11", "world_11", "mlp_11"):
        m = load_model(artdir / "weights" / f"{name}.npz")
        out[name] = predict(m, swapped["visual"], swapped["telemetry"])
    core_fit = summary["core"]["weights"]
    def frozen(name, fit):
        out[name] = blend([out[k] for k in fit[name]["members"]], np.asarray(fit[name]["weights_xy"]))
    for name in ("cnn_world_axis", "cnn_world_scalar", "cnn_world_equal"):
        frozen(name, core_fit)
    if lutpath is not None:
        from text_probe import predict as lookup
        with np.load(lutpath) as f:
            out["text"] = lookup(swapped["telemetry"], f["qwen"])
        frozen("cnn_world_text_axis", summary["with_text"]["weights"])
    streams = ("visual", "telemetry")
    out["oracle_known_swap"] = posterior(b, streams) @ PATHS[:,-1]
    smooth = 0.01
    out["oracle_known_swap_smoothed"] = posterior(b, streams, contamination=smooth) @ PATHS[:,-1]
    out["oracle_stale_smoothed"] = posterior(swapped, streams, contamination=smooth) @ PATHS[:,-1]
    mask = nominal_support(swapped)
    subset = {k: swapped[k][mask] for k in streams}
    partial = posterior(subset, streams) @ PATHS[:,-1] if mask.any() else None
    boot = Bootstrap(len(y), BASE_SEED)
    pairs = [(a,"cnn_world_axis") for a in ["cnn_11","world_11","cnn_world_equal","mlp_11"]]
    result = {"design": "Post-hoc diagnostic, same IID test episodes and targets, exchanged raw sensor arrays, fixed nominal calibration.",
              "episodes": len(y), "scores": {k:metric(v,y) for k,v in out.items()},
              "paired_mse_gain": {a+"_minus_"+b:boot.mean(losses(out[a],y)-losses(out[b],y)) for a,b in pairs},
              "nominal_joint_model_zero_likelihood_episodes": int((~mask).sum()),
              "nominal_joint_model_support_fraction": float(mask.mean()),
              "oracle_stale_exact_supported_only": metric(partial,y[mask]) if partial is not None else None,
              "smoothing_uniform_emission_mixture": smooth}
    (artdir / "swap_stress.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:round(v["mse"],5) for k,v in result["scores"].items()}))
    print("Stale exact oracle zero-likelihood rows:", result["nominal_joint_model_zero_likelihood_episodes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    ap.add_argument("--text-lut", type=Path)
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        run(args.artifacts, args.text_lut)
