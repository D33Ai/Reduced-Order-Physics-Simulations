"""Matched-prefix evaluation of a frozen video predictor and a frozen language encoder."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load, render, SHIFTED_WEAK, WEAK
from text_probe import TRACKS, predict as predict_text, ridge_lut, track_ids
from eval import Bootstrap, PATHS, blend, case_dump, fit_weights, losses, metric, posterior


def fit_pixel_control(n):
    # Same training rows and linear ridge normalization used by the V-JEPA readouts.
    batch = load('train', n)
    x = render(batch['visual']).reshape(n,-1).astype(float)
    x0, y0 = x.mean(axis=0), batch['future'][:,-1].mean(axis=0)
    x -= x0
    kernel = x @ x.T
    kernel.flat[::n+1] += .03 * np.diag(kernel).mean()
    w = x.T @ np.linalg.solve(kernel, batch['future'][:,-1]-y0)
    return w, y0-x0@w


def text_controls(n, hidden):
    training = load('train', n)
    ids = track_ids(training['telemetry'])
    y = training['future'][:, -1]
    states = hidden.astype(float)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    kernel = states@states.T
    perm = np.random.default_rng(19071).permutation(len(TRACKS))
    features = np.eye(9)[np.asarray(TRACKS)].reshape(len(TRACKS), -1)
    kernels = {'qwen_matched': kernel, 'permuted_qwen': kernel[np.ix_(perm, perm)],
               'position_onehot': features@features.T/3, 'triplet_onehot': np.eye(len(TRACKS))}
    return {k:ridge_lut(v,ids,y) for k,v in kernels.items()}


def evaluate(root, text_path):
    out = root/'artifacts'/'foundation'
    video = np.load(out/'vjepa_predictions.npz')
    random_video = np.load(out/'vjepa_random_predictions.npz')
    text = np.load(text_path)
    n_train = len(video['train_row'])
    visual_w, visual_b = fit_pixel_control(n_train)
    luts = text_controls(n_train, np.load(text_path.with_name('text_hidden.npz'))['states'])
    np.savez_compressed(out/'foundation_matched_luts.npz', **luts)
    truth, pred = {}, {}
    for split in ('cal','test','shift'):
        ids = video[split+'_row']
        assert np.array_equal(ids,np.arange(len(ids)))
        batch = load(split,len(ids))
        target = batch['future'][:,-1]
        matched_text = text[split][ids]
        core = np.load(root/'artifacts'/'predictions'/(split+'.npz'))
        raw = render(batch['visual']).reshape(len(ids),-1).astype(float)
        oracle = posterior(batch,('visual','telemetry'),SHIFTED_WEAK if split=='shift' else WEAK)@PATHS[:,-1].astype(float)
        pred[split] = {'vjepa_pred':video[split+'_future_latent'], 'vjepa_enc':video[split+'_past'],
                       'random_vjepa':random_video[split+'_future_latent'], 'random_past':random_video[split+'_past'],
                       'qwen':matched_text, 'pixel_ridge':np.clip(raw@visual_w+visual_b,0,8),
                       'cnn':core['cnn_11'][ids], 'world':core['world_11'][ids], 'mlp':core['mlp_11'][ids], 'oracle':oracle}
        pred[split].update({k:predict_text(batch['telemetry'],lut) for k,lut in luts.items()})
        truth[split] = target
    fits = {}
    for name,keys,method in [('foundation_pair', ['vjepa_pred','qwen'],'axis'),
                             ('encoder_pair', ['vjepa_enc','qwen'],'axis'),
                             ('foundation_scalar',['vjepa_pred','qwen'],'scalar'),
                             ('foundation_equal',['vjepa_pred','qwen'],'mean'),
                             ('specialist_pair',['cnn','world'],'axis'),
                             ('matched_pair',['vjepa_pred','qwen_matched'],'axis'),
                             ('matched_equal',['vjepa_pred','qwen_matched'],'mean'),
                             ('matched_scalar',['vjepa_pred','qwen_matched'],'scalar'),
                             ('matched_past_pair',['vjepa_enc','qwen_matched'],'axis'),
                             ('permuted_pair',['vjepa_pred','permuted_qwen'],'axis'),
                             ('random_video_pair',['random_vjepa','qwen_matched'],'axis'),
                             ('double_random_pair',['random_vjepa','permuted_qwen'],'axis'),
                             ('numeric_pair',['pixel_ridge','position_onehot'],'axis'),
                             ('triplet_pair',['pixel_ridge','triplet_onehot'],'axis')]:
        a = np.stack([pred['cal'][k] for k in keys],-1)
        weights = np.full((2,len(keys)),1/len(keys)) if method=='mean' else fit_weights(a,truth['cal'],method=='axis')
        fits[name] = {'members':keys,'weights_xy':weights.tolist()}
        for split, forecasts in pred.items():
            forecasts[name] = blend([forecasts[k] for k in keys],weights)
    strongest = min(('vjepa_pred','qwen'),key=lambda k:np.mean(losses(pred['cal'][k],truth['cal'])))
    matched_best = min(('vjepa_pred','qwen_matched'), key=lambda k:np.mean(losses(pred['cal'][k],truth['cal'])))
    numeric_best = min(('numeric_pair','triplet_pair'), key=lambda k:np.mean(losses(pred['cal'][k],truth['cal'])))
    comparisons = [('matched_best_single',matched_best,'matched_pair'), ('matched_scalar','matched_scalar','matched_pair'),
                   ('matched_equal','matched_equal','matched_pair'), ('matched_random_video','random_video_pair','matched_pair'),
                   ('matched_double_random','double_random_pair','matched_pair'), ('visual_randomization','random_vjepa','vjepa_pred'), ('matched_nonpretrained',numeric_best,'matched_pair'),
                   ('matched_permuted','permuted_pair','matched_pair'), ('matched_past_pair','matched_past_pair','matched_pair'),('best_foundation_single',strongest, 'foundation_pair'),
                   ('equal_fusion','foundation_equal','foundation_pair'),
                   ('scalar_fusion','foundation_scalar','foundation_pair'),
                   ('early_fusion_mlp','mlp','foundation_pair'),
                   ('specialist_fusion','specialist_pair','foundation_pair'),
                   ('encoder_for_forecast','vjepa_enc','vjepa_pred'),
                   ('raw_pixels_for_forecast','pixel_ridge','vjepa_pred'),
                   ('encoder_for_fusion','encoder_pair','foundation_pair')]
    results = {'fits':fits, 'calibration_selected_best':strongest,'matched_best':matched_best,'matched_nonpretrained':numeric_best, 'metrics':{}, 'paired_gain':{}}
    for nsplit, split in enumerate(('cal','test','shift')):
        y, p = truth[split], pred[split]
        results['metrics'][split] = {k:metric(v,y) for k,v in p.items()}
        rows = {'row':np.arange(len(y)),'target_x':y[:,0], 'target_y':y[:,1]}
        for k,v in p.items():
            rows[k+'_x'], rows[k+'_y'] = v[:,0],v[:,1]
        case_dump(out/('foundation_'+split+'.csv.gz'), rows)
        if split=='cal':
            continue
        bootstrap=Bootstrap(len(y),seed=42432+nsplit)
        results['paired_gain'][split] = {key:bootstrap.mean(losses(p[reference],y)-losses(p[subject],y))
                                           for key,reference,subject in comparisons}
    (out/'foundation_fusion.json').write_text(json.dumps(results,indent=2)+'\n')
    print('fusion weights',fits['foundation_pair'])
    for split in ('test','shift'):
        print(split, {k:round(v['mse'],3) for k,v in results['metrics'][split].items()})
        print('paired gain:',results['paired_gain'][split]['best_foundation_single'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text',type=Path,default=Path('outputs/text_predictions.npz'))
    args=parser.parse_args()
    evaluate(Path(__file__).resolve().parents[1],args.text)
