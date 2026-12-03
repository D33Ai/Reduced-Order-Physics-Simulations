"""Exploratory four-way sensor routing after the one-axis reversal stress test."""

import argparse
import json
from pathlib import Path

import numpy as np

from feedback import feedback_fuse
from verify_source import RESULTS, STUDY, use_source
from run_experiment import (
    FrozenPair, SensorGate, interval, loss, mix, persistent_gate, schedules, sigmoid, track_code,
)


def axis_evidence(gate, visual, telemetry):
    ratio = gate.log_ratio
    return np.column_stack((ratio[track_code(telemetry, 0)] - ratio[track_code(visual, 0)],
                            ratio[track_code(visual, 1)] - ratio[track_code(telemetry, 1)]))


def route_four(candidates, probabilities):
    """Candidates are arrays for unchanged wiring, x swap, y swap, and both."""
    px, py = probabilities.T
    mass = np.column_stack(((1 - px) * (1 - py), px * (1 - py), (1 - px) * py, px * py))
    np.testing.assert_allclose(mass.sum(axis=1), 1.0, atol=1.e-12)
    return np.einsum("nh,hnd->nd", mass, candidates)


def score_observations(pair, gate, visual, telemetry, truth):
    # Evaluate all four rewiring hypotheses on received readings only.
    (cnn, world), (both_cnn, both_world) = pair.both_orders(visual, telemetry)
    x_visual = np.where([True, False], telemetry, visual)
    x_telemetry = np.where([True, False], visual, telemetry)
    (x_cnn, x_world), (y_cnn, y_world) = pair.both_orders(x_visual, x_telemetry)
    candidates = np.stack([mix(w, c, pair.cnn_weight) for c, w in
                           ((cnn, world), (x_cnn, x_world), (y_cnn, y_world), (both_cnn, both_world))])
    evidence = axis_evidence(gate, visual, telemetry)
    joint = gate.evidence(visual, telemetry)
    np.testing.assert_allclose(evidence.sum(axis=1), joint, atol=1.e-12)
    history = np.column_stack((persistent_gate(evidence[:, 0]), persistent_gate(evidence[:, 1])))
    forecasts = {
        "axis_current": route_four(candidates, sigmoid(evidence)),
        "axis_history": route_four(candidates, history),
        "route_current": mix(candidates[0], candidates[3], sigmoid(joint)[:, None]),
        "route_history": mix(candidates[0], candidates[3], persistent_gate(joint)[:, None]),
        "fixed": candidates[0],
        "equal": (cnn + world) / 2,
        "feedback32": feedback_fuse(cnn, world, truth, pair.cnn_weight)[0],
    }
    return {name: float(loss(values, truth).mean()) for name, values in forecasts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STUDY)
    parser.add_argument("--out", type=Path, default=RESULTS / "axis_routing.json")
    args = parser.parse_args()
    use_source(args.source)
    import data

    train = data.load("train", 8192)
    gate = SensorGate(train["visual"], train["telemetry"])
    pair = FrozenPair(args.source)
    result = {
        "design": "Post-hoc extension after the partial-swap test. Same nominal frequency table, frozen members and blending weights, independent x/y routing scores, no new fitted parameters. The four-way gate receives no endpoint outcomes or true fault indicators.",
        "metric": "endpoint mean squared coordinate error (cells squared)",
        "switch_chance_per_axis": 1 / 16,
        "initial_swap_probability_per_axis": 0.5,
        "episodes_original": 2048,
        "fresh_stream_seeds": [880001, 880024],
        "fresh_episodes_per_stream": 256,
        "fresh_interval": "5,000 paired percentile bootstrap resamples of 24 independent per-stream mean differences. The same underlying streams recur across scenarios.",
        "original": {}, "fresh": {}, "fresh_per_stream": [],
    }
    for run in range(25):
        if run:
            data.SPLIT_SEEDS["fresh"] = 880000 + run
            batch = data.load("fresh", 256)
        else:
            batch = data.load("test", 2048)
        visual, telemetry, truth = batch["visual"], batch["telemetry"], batch["future"][:, -1]
        masks = {name: np.repeat(mask[:, None], 2, axis=1)
                 for name, mask in schedules(len(truth), 371900 + run).items()}
        masks.update(x_only=np.broadcast_to([True, False], (len(truth), 2)),
                     y_only=np.broadcast_to([False, True], (len(truth), 2)))
        rows = {}
        for scenario, mask in masks.items():
            observed_v = np.where(mask[:, None, :], telemetry, visual)
            observed_t = np.where(mask[:, None, :], visual, telemetry)
            rows[scenario] = score_observations(pair, gate, observed_v, observed_t, truth)
        if run:
            result["fresh_per_stream"].append({"seed": 880000 + run, "scenarios": rows})
        else:
            result["original"] = rows

    for scenario in result["original"]:
        rows = [stream["scenarios"][scenario] for stream in result["fresh_per_stream"]]
        series = {model: np.array([r[model] for r in rows]) for model in rows[0]}
        gains = {}
        for method, baseline in (("axis_current", "route_current"), ("axis_history", "route_history"),
                                 ("axis_history", "feedback32"), ("axis_history", "fixed")):
            gain = series[baseline] - series[method]
            gains[baseline + "_minus_" + method] = {"mean": float(gain.mean()), "ci95": interval(gain)}
        result["fresh"][scenario] = {"mse": {k: float(x.mean()) for k, x in series.items()},
                                     "paired_gains": gains}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    for scenario, row in result["fresh"].items():
        print(scenario, {k: round(v, 4) for k, v in row["mse"].items()})


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
