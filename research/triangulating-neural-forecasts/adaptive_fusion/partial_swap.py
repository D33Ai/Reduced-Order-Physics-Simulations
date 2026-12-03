"""Post-hoc stress test of a two-state sensor gate under partial port swaps."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_experiment import FrozenPair, SensorGate, fit_output_weights, interval, loss, mix, score_observed
from verify_source import RESULTS, STUDY, use_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY)
    parser.add_argument("--out", type=Path, default=RESULTS / "partial_swap.json")
    args = parser.parse_args()
    use_source(args.source)
    import data

    train = data.load("train", 8192)
    gate = SensorGate(train["visual"], train["telemetry"])
    pair = FrozenPair(args.source)
    cal = data.load("cal", 1024)
    cal_cnn, cal_world = pair.both_orders(cal["visual"], cal["telemetry"])[1]
    reversed_weights = fit_output_weights(cal_cnn, cal_world, cal["future"][:, -1])

    batch = data.load("test", 2048)
    visual, telemetry = batch["visual"], batch["telemetry"]
    truth = batch["future"][:, -1]
    output = {
        "design": "Post-hoc partial-port stress on the original test episodes with unchanged endpoint targets, frozen gate and frozen expert calibrations.",
        "metric": "endpoint mean squared coordinate error (cells squared)",
        "episodes": len(truth),
        "gate_states": ["whole port nominal", "whole port reversed"],
        "scenarios": {},
    }
    for name, mask in (("nominal", [False, False]), ("both", [True, True]),
                       ("x_only", [True, False]), ("y_only", [False, True])):
        observed_v = np.where(mask, telemetry, visual)
        observed_t = np.where(mask, visual, telemetry)
        # Undoing the known fault exactly restores both raw streams. The
        # resulting frozen-fusion score is therefore identical in all cases.
        np.testing.assert_array_equal(np.where(mask, observed_t, observed_v), visual)
        np.testing.assert_array_equal(np.where(mask, observed_v, observed_t), telemetry)
        predictions = pair.both_orders(observed_v, observed_t)
        if name == "nominal":
            cnn, world = predictions[0]
            known_loss = loss(mix(world, cnn, pair.cnn_weight), truth)
        losses, weights = score_observed(pair, predictions, gate.evidence(observed_v, observed_t),
                                         truth, reversed_weights)
        delta = losses["fixed"] - losses["route_current"]
        output["scenarios"][name] = {
            "swapped_xy": mask,
            "mse": {k: float(a.mean()) for k, a in losses.items()},
            "known_wiring_frozen_pair_mse": float(known_loss.mean()),
            "fixed_minus_route_current_mean": float(delta.mean()),
            "fixed_minus_route_current_paired_episode_ci95": interval(delta),
            "mean_probability_full_reversal": {
                method: float(weights[method].mean()) for method in ("route_current", "route_history")
            },
        }
        print(name, {key: round(losses[key].mean().item(), 4) for key in
                     ("fixed", "output_gate", "route_current", "route_history")})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
