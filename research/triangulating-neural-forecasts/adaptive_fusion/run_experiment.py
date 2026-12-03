"""Replay a frozen two-sensor forecasting experiment and test adaptive fusion."""
import argparse
import csv
import gzip
import io
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from feedback import feedback_fuse
from verify_source import RESULTS, STUDY, use_source


@contextmanager
def episode_csv(path):
    """Stream the episode table with a reproducible gzip header."""
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as packed:
            with io.TextIOWrapper(packed, encoding="utf-8", newline="") as detail:
                yield detail


def track_code(stream, axis):
    """Map a three-reading sequence on a nine-cell axis to 0..728."""
    return stream[:, :, axis] @ np.array([81, 9, 1])


class SensorGate:
    """Learn nominal reliable/noisy track frequencies without endpoint labels."""

    def __init__(self, visual, telemetry):
        reliable = np.concatenate([track_code(visual, 0), track_code(telemetry, 1)])
        weak = np.concatenate([track_code(telemetry, 0), track_code(visual, 1)])
        # Both groups have the same size and use the same smoothing constant.
        self.log_ratio = np.log(
            (np.bincount(reliable, minlength=729) + 0.5)
            / (np.bincount(weak, minlength=729) + 0.5)
        )

    def evidence(self, visual, telemetry):
        """Positive means evidence for exchanged input ports."""
        ratio = self.log_ratio
        return (ratio[track_code(telemetry, 0)] - ratio[track_code(visual, 0)]
                + ratio[track_code(visual, 1)] - ratio[track_code(telemetry, 1)])


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def persistent_gate(evidence, switch_chance=1 / 16):
    """Filter the sequence forwards, using only present and past sensor reads."""
    weights = np.empty(len(evidence))
    previous = 0.5
    for i, log_ratio in enumerate(evidence):
        prior = switch_chance + (1 - 2 * switch_chance) * previous
        previous = sigmoid(log_ratio + np.log(prior / (1 - prior)))
        weights[i] = previous
    return weights


def mix(first, second, second_weight):
    return first + second_weight * (second - first)


def loss(forecast, truth):
    return ((forecast - truth) ** 2).mean(axis=1)


def fit_output_weights(cnn, world, truth):
    diff = cnn - world
    denominator = (diff ** 2).sum(axis=0)
    return np.clip(np.divide((diff * (truth - world)).sum(axis=0), denominator,
                             out=np.full(2, 0.5), where=denominator > 0), 0, 1)


class FrozenPair:
    def __init__(self, original):
        from models import load_model
        artifacts = original / "artifacts"
        self.members = [load_model(artifacts / "weights" / f"{kind}_11.npz")
                        for kind in ("cnn", "world")]
        self.published = json.loads((artifacts / "evaluation" / "summary.json").read_text())["core"]
        axis = self.published["weights"]["cnn_world_axis"]
        assert axis["members"] == ["cnn_11", "world_11"]
        self.cnn_weight = np.asarray(axis["weights_xy"])[:, 0]

    def both_orders(self, visual, telemetry):
        from models import predict
        # Two alternative assignments to the exact same frozen architectures.
        return np.asarray([[predict(model, v, t).astype(float) for model in self.members]
                           for v, t in ((visual, telemetry), (telemetry, visual))])


def score_observed(pair, predictions, observed_evidence, truth, reversed_cnn_weight):
    (cnn, world), (other_cnn, other_world) = predictions
    normal_route = mix(world, cnn, pair.cnn_weight)
    other_route = mix(other_world, other_cnn, pair.cnn_weight)
    local = sigmoid(observed_evidence)
    persistent = persistent_gate(observed_evidence)
    feedback, feedback_w = feedback_fuse(cnn, world, truth, pair.cnn_weight)
    gated_cnn_weight = mix(pair.cnn_weight, reversed_cnn_weight, local[:, None])
    forecasts = {
        "cnn": cnn, "world": world, "equal": (cnn + world) / 2,
        "fixed": normal_route, "feedback32": feedback,
        "output_gate": mix(world, cnn, gated_cnn_weight),
        "route_current": mix(normal_route, other_route, local[:, None]),
        "route_history": mix(normal_route, other_route, persistent[:, None]),
    }
    return ({name: loss(p, truth) for name, p in forecasts.items()},
            {"route_current": local, "route_history": persistent,
             "feedback_x": feedback_w[:, 0], "feedback_y": feedback_w[:, 1]})


def schedules(n, seed):
    rng = np.random.default_rng(seed)
    return {"nominal": np.zeros(n, dtype=bool), "reversed": np.ones(n, dtype=bool),
            "iid_mix": rng.random(n) < 0.5,
            "blocks32": ((np.arange(n) // 32) % 2).astype(bool)}


def interval(values, seed=208411, replicates=5000):
    """Paired percentile interval; callers supply independent resampling units."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    parts = []
    for start in range(0, replicates, 100):
        draws = rng.integers(len(values), size=(min(100, replicates - start), len(values)))
        parts.extend(values[draws].mean(axis=1))
    return [float(v) for v in np.quantile(parts, [0.025, 0.975])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=STUDY)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    use_source(args.source)
    import data

    args.out.mkdir(parents=True, exist_ok=True)
    pair = FrozenPair(args.source)
    train = data.load("train", 8192)
    gate = SensorGate(train["visual"], train["telemetry"])
    del train
    calibration = data.load("cal", 1024)
    cal_cnn, cal_world = pair.both_orders(calibration["visual"], calibration["telemetry"])[1]
    reversed_weights = fit_output_weights(cal_cnn, cal_world, calibration["future"][:, -1])
    summary = {"metric": "endpoint mean squared coordinate error (cells squared)",
               "fresh_seed_range": [880001, 880024],
               "fresh_streams": 24, "episodes_per_fresh_stream": 256,
               "nominal_cnn_weight": pair.cnn_weight.tolist(),
               "reversed_calibration_cnn_weight": reversed_weights.tolist(),
               "original": {}, "fresh": {}, "checks": {}}
    seed_rows = []
    with episode_csv(args.out / "original_episode_losses.csv.gz") as detail:
        writer = None
        for run in range(25):
            if run == 0:
                batch = data.load("test", 2048)
            else:
                # Same unchanged nominal simulator and noise laws, independent RNG streams.
                data.SPLIT_SEEDS["fresh"] = 880000 + run
                batch = data.load("fresh", 256)
            v, t, truth = batch["visual"], batch["telemetry"], batch["future"][:, -1]
            predictions = pair.both_orders(v, t)
            evidence = gate.evidence(v, t)
            np.testing.assert_allclose(gate.evidence(t, v), -evidence, atol=1.e-12)
            known_wiring = mix(predictions[0, 1], predictions[0, 0], pair.cnn_weight)
            for scenario, mask in schedules(len(v), 371900 + run).items():
                # Reuse deterministic member forecasts on both possible assignments.
                # Construct the actual delivered observations for the gate in every case.
                observed_v = np.where(mask[:, None, None], t, v)
                observed_t = np.where(mask[:, None, None], v, t)
                observed_preds = np.where(mask[None, None, :, None], predictions[::-1], predictions)
                losses, weights = score_observed(pair, observed_preds, gate.evidence(observed_v, observed_t),
                                                 truth, reversed_weights)
                losses["known_wiring_frozen_pair"] = loss(known_wiring, truth)
                means = {k: float(a.mean()) for k, a in losses.items()}
                means["fraction_reversed"] = float(mask.mean())
                for name in ("route_current", "route_history"):
                    # An exact tie counts as half a correct identification.
                    signed = (2 * mask.astype(int) - 1) * (weights[name] - 0.5)
                    means[name + "_accuracy"] = float(np.mean((signed > 0) + 0.5 * (signed == 0)))
                if run == 0:
                    summary["original"][scenario] = means
                    if scenario in ("reversed", "nominal"):
                        means["fixed_minus_current_95ci"] = interval(losses["fixed"] - losses["route_current"])
                    if scenario == "blocks32":
                        by_age = {}
                        age = np.arange(len(v)) % 32
                        for low, high in ((0, 0), (1, 3), (4, 7), (8, 31)):
                            selected = (age >= low) & (age <= high) & (np.arange(len(v)) >= 32)
                            by_age[f"{low}-{high}"] = {k: float(x[selected].mean()) for k,x in losses.items()}
                        means["mse_after_each_switch"] = by_age
                    for i in range(len(v)):
                        row = {"scenario": scenario, "episode": i, "reversed": int(mask[i]),
                               "target_x": int(truth[i, 0]), "target_y": int(truth[i, 1])}
                        row.update({k + "_mse": a[i] for k,a in losses.items()})
                        row.update({k + "_weight": a[i] for k,a in weights.items()})
                        if writer is None:
                            writer = csv.DictWriter(detail, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                else:
                    seed_rows.append({"seed": 880000 + run, "scenario": scenario, **means})
    for scenario in summary["original"]:
        rows = [r for r in seed_rows if r["scenario"] == scenario]
        series = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("seed", "scenario")}
        scores = {k: float(v.mean()) for k,v in series.items()}
        scores["paired_gains"] = {}
        for baseline, method in [("fixed", "feedback32"), ("fixed", "output_gate"),
                                 ("output_gate", "route_current"), ("fixed", "route_current"),
                                 ("equal", "route_current"), ("fixed", "route_history"),
                                 ("route_current", "route_history")]:
            d = series[baseline] - series[method]
            scores["paired_gains"][f"{baseline}_minus_{method}"] = {
                "mean": float(d.mean()), "ci95_over_streams": interval(d)}
        summary["fresh"][scenario] = scores
    replay = summary["original"]
    published = json.loads((args.source / "artifacts" / "swap_stress.json").read_text())["scores"]
    for model, original_model in (("fixed","cnn_world_axis"), ("equal","cnn_world_equal"),
                                  ("cnn","cnn_11"), ("world","world_11")):
        for scenario, ref in (("nominal", pair.published["scores"]["test"]),
                              ("reversed", published)):
            np.testing.assert_allclose(replay[scenario][model], ref[original_model]["mse"], atol=2.e-5, rtol=0)
    assert replay["reversed"]["known_wiring_frozen_pair"] == replay["nominal"]["fixed"]
    # Verify forward filtering is invariant to future observation changes.
    probe = np.array([0.1, -0.5, 4.0, -2.0, 3.0])
    np.testing.assert_array_equal(persistent_gate(probe)[:3], persistent_gate(probe[:3]))
    summary["checks"] = {"published_single_and_fusion_scores_replayed": True,
                         "known_wiring_reproduces_nominal": True, "evidence_antisymmetric": True,
                         "filter_prefix_invariance": True}
    with (args.out / "fresh_stream_scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(seed_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(seed_rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    for dataset in ("original", "fresh"):
        for scenario, scores in summary[dataset].items():
            print(dataset, scenario, {k: round(scores[k], 4) for k in
                  ("fixed","equal","feedback32","route_current","route_history","known_wiring_frozen_pair")})


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        main()
