"""Audit seed-11 CNN sensor-edit responses via exact piecewise integration."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from data import intervene, load
from models import features, forward, load_model


def pieces(lo, hi, midpoint, value, slope, thresholds=(0.0,)):
    """Partition an existing affine region where coordinates cross a threshold."""
    moving = np.abs(slope) > 1e-13
    roots = [midpoint + (level - value[moving]) / slope[moving] for level in thresholds]
    inner = np.concatenate(roots)
    inner = inner[(inner > lo + 1e-13) & (inner < hi - 1e-13)]
    edges = np.unique(np.r_[lo, inner, hi])
    return zip(edges[:-1], edges[1:])


def endpoint(w, patch):
    value, _ = forward("cnn", w, patch[None])
    return np.clip(4 * (value[0] + 1), 0, 8)


def decompose(w, start, finish):
    """Allocate a change to the removal and addition pixels in each input frame."""
    # The rasterizer and unrolling are linear in pixel intensity. Each feature
    # slot corresponds to (frame, local y, local x) for a spatial patch.
    sources = np.zeros((3, 2, 25, 27))
    for frame in range(3):
        span = slice(frame*9, (frame+1)*9)
        before, after = start[:, span], finish[:, span]
        if not np.array_equal(before, after):
            sources[frame, 0, :, span] = -before
            sources[frame, 1, :, span] = after
    first = (start @ w["Wconv"] + w["bconv"]).ravel()
    dfirst = (sources.reshape(6, 25, 27) @ w["Wconv"]).reshape(6, -1)
    total1 = dfirst.sum(axis=0)
    allocations = np.zeros((6, 2))
    segments = 0
    for a, b in pieces(0, 1, 0, first, total1):
        m1 = (a + b) / 2
        z1 = first + m1 * total1
        z2 = np.maximum(z1, 0) @ w["Whid"] + w["bhid"]
        directions2 = (dfirst * (z1 > 0)) @ w["Whid"]
        total2 = directions2.sum(axis=0)
        for c, d in pieces(a, b, m1, z2, total2):
            m2 = (c + d) / 2
            hidden = z2 + (m2-m1) * total2
            raw = 4 * (np.maximum(hidden, 0) @ w["Wout"] + w["bout"] + 1)
            directions3 = 4 * ((directions2 * (hidden > 0)) @ w["Wout"])
            total3 = directions3.sum(axis=0)
            for e, f in pieces(c, d, m2, raw, total3, (0.0, 8.0)):
                q = raw + ((e + f)/2 - m2) * total3
                allocations += (f-e) * directions3 * ((q > 0) & (q < 8))
                segments += 1
    return allocations.reshape(3, 2, 2), segments


def chronological(w, start, finish):
    """Change one complete frame at a time and measure consecutive differences."""
    current = start.copy()
    last = endpoint(w, current)
    scores = []
    for frame in range(3):
        span = slice(frame*9, (frame+1)*9)
        current[:, span] = finish[:, span]
        value = endpoint(w, current)
        scores.append(value-last)
        last = value
    return np.stack(scores)


def run(n, output, weights):
    _, archived = load_model(weights)
    # Double precision avoids mistaking float32 BLAS accumulation differences for
    # integral error. Only precision changes, the learned tensor values stay fixed.
    w = {name: value.astype(float) for name, value in archived.items()}
    batch = load("test", n)
    starts = features("cnn", batch["visual"], None).astype(float)
    records, segment_counts, errors, frame_changes = [], [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for axis in range(2):
            for offset in (-1, 1):
                edited = intervene(batch, "visual", axis, offset)
                ends = features("cnn", edited["visual"], None).astype(float)
                for episode, (start, end) in enumerate(zip(starts, ends)):
                    allocations, segments = decompose(w, start, end)
                    frame = allocations.sum(axis=1)
                    ordered = chronological(w, start, end)
                    orig, changed = endpoint(w, start), endpoint(w, end)
                    errors.append(np.abs(changed-orig-frame.sum(axis=0)).max())
                    segment_counts.append(segments)
                    strengths = np.stack((np.linalg.norm(frame, axis=1), np.linalg.norm(ordered, axis=1)))
                    ranking = np.sort(strengths, axis=1)
                    eligible = bool(np.all(ranking[:, -1] - ranking[:, -2] > 1e-9))
                    if eligible:
                        frame_changes.append(bool(strengths[0].argmax() != strengths[1].argmax()))
                    records.append({"episode": episode, "axis": int(axis), "offset": int(offset),
                                    "base_pixels_xy": batch["visual"][episode].tolist(),
                                    "edited_pixels_xy": edited["visual"][episode].tolist(),
                                    "base_output": orig.tolist(), "edited_output": changed.tolist(),
                                    "integrated_remove_add_xy_by_frame": allocations.tolist(),
                                    "chronological_xy_by_frame": ordered.tolist(),
                                    "affine_intervals": int(segments)})
    result = {"test_episodes": n, "edits_per_episode": 4, "model": "cnn_11",
              "total_edits": len(records), "max_abs_residual_grid_cells": float(np.max(errors)),
              "median_affine_intervals": float(np.median(segment_counts)),
              "unique_dominant_frames_on_both_paths": len(frame_changes),
              "different_dominant_frame_count": int(np.sum(frame_changes)), "records": records}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "records"}, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--weights", type=Path, default=Path("artifacts/weights/cnn_11.npz"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/path_audit.json"))
    args = ap.parse_args()
    run(args.episodes, args.out, args.weights)
