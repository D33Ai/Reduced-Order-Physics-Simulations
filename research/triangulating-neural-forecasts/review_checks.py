"""Independent finite-state checks on the released synthetic observations and scores."""
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from data import load


def physical_paths():
    """Step directly, independently of data.reflect and eval.PATHS."""
    paths = []
    for start, direction in itertools.product(range(9), (-1, 1)):
        positions = [start]
        for _ in range(5):
            if not 0 <= positions[-1] + direction <= 8:
                direction *= -1
            positions.append(positions[-1] + direction)
        paths.append(positions)
    return np.array(paths)


def triplet_probabilities(paths, law):
    """Enumerate every clipped, noisy three-symbol observation for every start."""
    emit = np.zeros((9, 9))
    for true, idx in itertools.product(range(9), range(len(law))):
        measured = min(8, max(0, true + idx - len(law) // 2))
        emit[true, measured] += law[idx]
    tracks = np.array(list(itertools.product(range(9), repeat=3)))
    probabilities = np.ones((18, len(tracks)))
    for t in range(3):
        probabilities *= emit[paths[:, t], :][:, tracks[:, t]]
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    return probabilities


def physics_reference(weak_law):
    """Exact population Bayes risk and expected endpoint at each sensor triplet pair."""
    path = physical_paths()
    y = path[:, -1]
    strong = triplet_probabilities(path, [0.05, 0.9, 0.05])
    weak = triplet_probabilities(path, weak_law)
    mass = strong.T @ weak / len(y)
    total = (strong.T * y) @ weak / len(y)
    np.testing.assert_allclose(mass.sum(), 1)
    mean_at_pair = np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)
    # E[(Y-E[Y|O])²] = E[Y²] - E[E[Y|O]²].
    population_risk = np.mean(y*y) - np.sum(mass * mean_at_pair**2)
    return float(population_risk), mean_at_pair


def tuples(observations):
    return list(map(tuple, observations.reshape(len(observations), -1)))


def count_overlap(train, test):
    paths = lambda b: np.concatenate((b['history'], b['future']), axis=1)
    paired = lambda b: np.concatenate((b['visual'], b['telemetry']), axis=1)
    sensors = {
        'physical_path': paths, 'paired_inputs': paired,
        'visual': lambda b: b['visual'], 'telemetry': lambda b: b['telemetry'],
        'telemetry_x': lambda b: b['telemetry'][:, :, 0],
        'telemetry_y': lambda b: b['telemetry'][:, :, 1],
    }
    rows = {}
    for name, select in sensors.items():
        train_set = set(tuples(select(train)))
        test_rows = tuples(select(test))
        rows[name] = dict(
            unique_training=len(train_set), unique_test=len(set(test_rows)),
            heldout_matching_any_training=sum(row in train_set for row in test_rows),
        )
    return rows


def main():
    root = Path(__file__).resolve().parent
    results = {}
    train = load('train', 8192)
    folder = root / 'artifacts' / 'evaluation'
    summary = json.loads((folder / 'summary.json').read_text())['core']['scores']
    for split, weak in [('test', [.15, .20, .30, .20, .15]),
                        ('shift', [.07, .13, .16, .28, .16, .13, .07])]:
        b = load(split, 2048)
        y = b['future'][:, -1]
        risk, means = physics_reference(weak)
        vid = np.einsum('ntd,t->nd', b['visual'], [81, 9, 1])
        tel = np.einsum('ntd,t->nd', b['telemetry'], [81, 9, 1])
        physical = np.column_stack((means[vid[:, 0], tel[:, 0]], means[tel[:, 1], vid[:, 1]]))
        with gzip.open(folder / f'per_case_{split}.csv.gz', 'rt') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(y)
        def pair(name):
            return np.array([[float(r[name+'_x']), float(r[name+'_y'])] for r in rows])
        np.testing.assert_array_equal(pair('target'), y)
        np.testing.assert_allclose(pair('oracle_both'), physical, rtol=0, atol=1e-7)
        empirical = {}
        for model in ('oracle_both', 'cnn_11', 'world_11', 'cnn_world_axis', 'mlp_11'):
            per_episode = np.mean((pair(model) - y) ** 2, axis=1)
            empirical[model] = float(per_episode.mean())
            np.testing.assert_allclose(empirical[model], summary[split][model]['mse'], rtol=0, atol=1e-7)
        results[split] = dict(overlap=count_overlap(train, b), population_bayes_mse=risk,
                              empirical_mse=empirical)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
