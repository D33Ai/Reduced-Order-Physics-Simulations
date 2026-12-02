"""Refit three networks on a deterministic disjoint partition of clean 2D trajectories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load
from eval import blend, fit_weights, losses, metric
from models import features, fit, predict

MASK_SEED = 128534
SKIP = 10000
SIZES = {'train': 8192, 'cal': 1024, 'heldout': 2048, 'familiar': 2048}
CODES = {'train': [0, 1, 2, 3, 4], 'cal': [5], 'heldout': [6, 7], 'familiar': [0, 1, 2, 3, 4]}
REGIME = {'train': 'train', 'cal': 'cal', 'heldout': 'test', 'familiar': 'test'}


def phase_ids(history):
    """0..15 for one reflected coordinate (wall directions collapse to one)."""
    p = history[:, 0]
    rising = history[:, 1] > p
    return np.where(rising, p, -p) % 16


def partition():
    rng = np.random.default_rng(MASK_SEED)
    x, y = rng.permutation(16), rng.permutation(16)
    matrix = (x[:, None] + y[None, :]) % 8
    return x, y, matrix


def sample(name, matrix):
    n = SIZES[name]
    total = 2 * n * 8 // len(CODES[name])
    while True:
        pool = load(REGIME[name], SKIP + total)
        phases = phase_ids(pool['history'][SKIP:])
        codes = matrix[phases[:, 0], phases[:, 1]]
        ids = np.flatnonzero(np.isin(codes, CODES[name]))[:n]
        if len(ids) == n:
            break
        total *= 2
    selected = {k: v[SKIP + ids] for k, v in pool.items()}
    names = 16 * phases[ids, 0] + phases[ids, 1]
    allowed = np.flatnonzero(np.isin(matrix, CODES[name]).ravel())
    np.testing.assert_array_equal(np.unique(names), allowed)
    return selected, names, SKIP + ids


def gain(reference, subject, path_names, rng):
    """Paired episode bootstrap and sensitivity to weights assigned to clean paths."""
    d = reference - subject
    resampled = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
    _, ids = np.unique(path_names, return_inverse=True)
    n = np.bincount(ids)
    sums = np.bincount(ids, weights=d)
    # Reweight entire paths while keeping all observed noise replicates for each.
    idx = rng.integers(len(n), size=(2000, len(n)))
    clustered = sums[idx].sum(axis=1) / n[idx].sum(axis=1)
    return {'estimate': float(d.mean()), 'episode_ci95': np.quantile(resampled, [.025,.975]).tolist(),
            'path_reweight_percentiles': np.quantile(clustered, [.025,.975]).tolist()}


def run(output, seeds):
    output.parent.mkdir(parents=True, exist_ok=True)
    x_perm, y_perm, matrix = partition()
    data, path_ids, source_indices = {}, {}, {}
    for name in SIZES:
        data[name], path_ids[name], source_indices[name] = sample(name, matrix)
    sets = {s: set(ids) for s, ids in path_ids.items()}
    assert sets['train'].isdisjoint(sets['cal'])
    assert sets['train'].isdisjoint(sets['heldout'])
    assert sets['cal'].isdisjoint(sets['heldout'])
    assert sets['train'] == sets['familiar']
    assert set(source_indices['heldout']).isdisjoint(source_indices['familiar'])
    trains = data['train']
    result = {
        'design':'Exploratory secondary check, fixed mask and nominal noise. Fresh initializations fit on a restricted subset of clean trajectories.',
        'phase':'At t0, if x1 > x0 take x0, otherwise (-x0) mod 16, likewise y; each phase has one unique six-frame clean path.',
        'mask_seed': MASK_SEED, 'x_permutation': x_perm.tolist(), 'y_permutation': y_perm.tolist(),
        'partition':'(x_permutation[x_phase] + y_permutation[y_phase]) mod 8',
        'codes': CODES, 'sizes': SIZES, 'source_rng_splits': REGIME, 'source_prefix_skipped': SKIP,
        'bootstrap':'Two thousand replicates for each paired contrast. Episode percentiles fix fitted models and the selected joint-path support. Path reweighting resamples observed path groups as a sensitivity check. Both omit training and split-selection uncertainty.',
        'coverage': {}, 'runs': {},
    }
    for s, ids in path_ids.items():
        count = np.bincount(ids, minlength=256)
        occupied = count.reshape(16,16) > 0
        result['coverage'][s] = {
            'unique_joint_paths':int(occupied.sum()),
            'unique_x_components':int(occupied.any(axis=1).sum()),
            'unique_y_components':int(occupied.any(axis=0).sum()),
            'y_partners_per_x':occupied.sum(axis=1).tolist(),
            'x_partners_per_y':occupied.sum(axis=0).tolist(),
            'minimum_n_per_joint_path':int(count[count>0].min()),
            'maximum_n_per_joint_path':int(count.max())}
    records = {}
    for s in ('cal','familiar','heldout'):
        records[s+'_source_row'] = source_indices[s]
        records[s+'_path_id'] = path_ids[s]
        records[s+'_target'] = data[s]['future'][:, -1]
    for seed in seeds:
        pred = {s:{} for s in ('cal','familiar','heldout')}
        for kind in ('cnn','world','mlp'):
            features_train = features(kind, trains['visual'], trains['telemetry'])
            target = trains['future'] if kind == 'world' else trains['future'][:, -1]
            w = fit(kind, seed, features_train, target)
            for s in pred:
                pred[s][kind] = predict((kind,w), data[s]['visual'], data[s]['telemetry']).astype(float)
        members = ('cnn','world')
        scores = {'weights_order': list(members), 'contrasts': {}, 'metrics': {}}
        cal_y = data['cal']['future'][:, -1]
        w = fit_weights(np.stack([pred['cal'][k] for k in members], axis=-1), cal_y)
        scores['weights_xy'] = w.tolist()
        best = min(members, key=lambda k:losses(pred['cal'][k], cal_y).mean())
        scores['best_specialist_cal'] = best
        for i, (s, p) in enumerate(pred.items()):
            y = data[s]['future'][:, -1]
            p['joint'] = blend([p[k] for k in members], w)
            scores['metrics'][s] = {k:metric(v,y) for k,v in p.items()}
            for k,v in p.items():
                records[f'{s}_{k}_{seed}'] = v
            if s != 'cal':
                rng = np.random.default_rng(52000 + i + seed)
                joint_loss = losses(p['joint'], y)
                scores['contrasts'][s] = {
                    k+'_minus_joint': gain(losses(p[k], y), joint_loss, path_ids[s], rng)
                    for k in (best, 'mlp')}
        result['runs'][str(seed)] = scores
        print('seed',seed,'heldout MSE',{k:round(v['mse'],6) for k,v in scores['metrics']['heldout'].items()},flush=True)
    np.savez_compressed(output.with_name('heldout_path_predictions.npz'), **records)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',default=[11, 29, 47])
    parser.add_argument('--output',type=Path,default=Path('artifacts/heldout_paths.json'))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api='blas'):
        run(args.output, args.seeds)
