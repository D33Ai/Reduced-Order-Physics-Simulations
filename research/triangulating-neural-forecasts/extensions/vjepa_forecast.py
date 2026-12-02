"""Frozen V-JEPA 2 visual endpoint transfer. Run from the repository root."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, __version__ as transformers_version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load, render

MODEL_ID = 'facebook/vjepa2-vitl-fpc64-256'
REVISION = '995ed017ecd861661bf87bf134adf0e76927198c'
READOUT_LAMBDA = .03


def visual_features(model, visual, size, device):
    """Only three observed images enter the network. Query unseen t=5 token IDs."""
    images = torch.as_tensor(render(visual), device=device)[:, :, None]
    batch, steps = images.shape[:2]
    images = F.interpolate(images.flatten(0, 1), size=(size, size), mode='nearest')
    images = images.reshape(batch, steps, 1, size, size).expand(-1, -1, 3, -1, -1)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 1, 3, 1, 1)
    # Duplicate each event for the pretrained two-frame patch embedding.
    video = ((images - mean) / std).repeat_interleave(model.config.tubelet_size, dim=1)
    encoded = model.encoder(pixel_values_videos=video).last_hidden_state
    spatial_tokens = (size // model.config.patch_size) ** 2
    context = torch.arange(steps * spatial_tokens, device=device).expand(batch, -1)
    target = torch.arange(5 * spatial_tokens, 6 * spatial_tokens, device=device).expand(batch, -1)
    # Direct predictor API permits future positions without padding the encoder with fake frames.
    forecast = model.predictor(encoded, context_mask=[context], target_mask=[target]).last_hidden_state
    if encoded.shape[1] != steps * spatial_tokens or forecast.shape[1] != spatial_tokens:
        raise ValueError('unexpected temporal/spatial token layout')
    return {'past': encoded[:, -spatial_tokens:].flatten(1).float().cpu().numpy(),
            'future_latent': forecast.flatten(1).float().cpu().numpy()}


def fit_readout(features, target):
    """Ridge on centered features; penalty proportional to training mean squared norm."""
    X = features.astype(np.float64)
    offset = X.mean(axis=0)
    X -= offset
    kernel = X @ X.T
    penalty = READOUT_LAMBDA * np.diag(kernel).mean()
    kernel.flat[::len(kernel) + 1] += penalty
    y0 = target.mean(axis=0)
    w = X.T @ np.linalg.solve(kernel, target-y0)
    return w, y0 - offset @ w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=MODEL_ID, help='HF repo ID or complete pinned snapshot directory')
    parser.add_argument('--train', type=int, default=256)
    parser.add_argument('--cal', type=int, default=96)
    parser.add_argument('--test', type=int, default=128)
    parser.add_argument('--shift', type=int, default=128)
    parser.add_argument('--size', type=int, default=48)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--random-control', action='store_true', help='Use fixed random weights with the same architecture')
    parser.add_argument('--precision', choices=['bfloat16','float32'], default='bfloat16')
    parser.add_argument('--output', type=Path, default=Path('artifacts/foundation'))
    args = parser.parse_args()
    if args.size % 16 or min(args.train,args.cal,args.test,args.shift,args.batch,args.threads) < 1:
        parser.error('positive split and compute sizes required; frames must be divisible by 16')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(args.checkpoint, revision=REVISION)
    config.crop_size = args.size  # use matching 2D rotary positions for our resized grid
    config.image_size = args.size
    if args.random_control:
        torch.manual_seed(41071)
        model = AutoModel.from_config(config, attn_implementation='sdpa').to(getattr(torch,args.precision))
        prefix = 'vjepa_random'
    else:
        model = AutoModel.from_pretrained(args.checkpoint, config=config, revision=REVISION,
                                          dtype=getattr(torch,args.precision), attn_implementation='sdpa')
        prefix = 'vjepa'
    model.to(device).eval().requires_grad_(False)
    start = time.monotonic()
    readouts, records, split_metrics = {}, {}, {}
    with torch.inference_mode():
        for split in ('train', 'cal', 'test', 'shift'):
            n = getattr(args, split)
            batch = load(split, n)
            target = batch['future'][:, -1].astype(np.float64)
            by_kind = {'past': [], 'future_latent': []}
            for lo in range(0, n, args.batch):
                feats = visual_features(model, batch['visual'][lo:lo+args.batch], args.size, device)
                for kind, part in feats.items():
                    by_kind[kind].append(part)
            split_metrics[split] = {}
            records[split+'_row'] = np.arange(n)
            for kind, parts in by_kind.items():
                features = np.concatenate(parts)
                if split == 'train':
                    readouts[kind] = fit_readout(features, target)
                w,b = readouts[kind]
                pred = np.clip(features.astype(np.float64) @ w + b, 0, 8)
                records[split+'_'+kind] = pred
                split_metrics[split][kind] = float(np.mean((target-pred)**2))
            print(split, split_metrics[split], 'elapsed_seconds', round(time.monotonic()-start, 1), flush=True)
    np.savez_compressed(args.output/(prefix+'_predictions.npz'), **records)
    np.savez_compressed(args.output/(prefix+'_readouts.npz'), **{kind+'_'+nm:arr for kind, values in readouts.items() for nm, arr in zip(('w','b'),values)})
    with (args.output/(prefix+'_run.json')).open('w') as fp:
        json.dump({'model':MODEL_ID, 'revision':REVISION, 'initialization':'random_seed_41071' if args.random_control else 'pretrained', 'parameters':sum(p.numel() for p in model.parameters()),
                   'versions':{'torch':str(torch.__version__),'transformers':transformers_version,'numpy':np.__version__},
                   'runtime':{'device':str(device),'dtype':args.precision,'crop':args.size,'threads':args.threads,
                              'batch':args.batch, 'seconds_after_load':round(time.monotonic()-start,2)},
                   'split_sizes':{s:getattr(args,s) for s in split_metrics}, 'mse':split_metrics}, fp, indent=2)


if __name__ == '__main__':
    main()
