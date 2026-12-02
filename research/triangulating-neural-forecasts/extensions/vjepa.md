# Can a pretrained video predictor add information to a language model's forecast?

We passed synthetic observations through Meta's public `facebook/vjepa2-vitl-fpc64-256` V-JEPA 2, using both its encoder and its latent predictor. We then tested its endpoint forecast alongside Qwen2.5-1.5B-Instruct. The primary transfer task is supervised. Each frozen model needs an endpoint readout fitted on labeled examples. Readout performance depends on these labels, the input representation, and the inductive biases of the readout as well as the checkpoint.

## Model and inference protocol

The checkpoint has 325,971,328 parameters, a 24-layer encoder, and a 12-layer predictor. We used release `995ed017ecd861661bf87bf134adf0e76927198c`, `model.safetensors`, SHA-256 `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b`. The original weights remain available under Meta's MIT license. [Model card](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) · [Pinned release](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/995ed017ecd861661bf87bf134adf0e76927198c) · [Transformers documentation](https://huggingface.co/docs/transformers/model_doc/vjepa2)

1. The three noisy visual observations produce one black image with a single white grid cell per time step. Nearest-neighbor scaling maps 9×9 to 48×48. We normalize three identical color channels with ImageNet means and standard deviations. Repeating each frame twice gives one two-frame tubelet per observed time step. The crop configuration is adjusted to 48 for the rotary positions to match the actual 3×3 patch grid. The 48-pixel resolution and six frames differ substantially from the checkpoint's nominal 256 pixels and 64 frames.
2. The encoder sees the three observed tubelets, 27 tokens in total. The predictor receives the encoder tokens and queries IDs 45–53, the nine spatial tokens at time 5. No future pixels, true positions, or telemetry enter this computation. Its output is a predicted *latent representation*, with 1,024 channels per spatial token. We also retain the encoder's nine spatial tokens at the last observed time. Both are flattened to 9,216 features.
3. For each set of features, fit a separate linear ridge readout on the first 256 training episodes. Center features and targets on train. Set the penalty to 0.03 times the mean diagonal of the training Gram matrix. Clip endpoint estimates to [0,8]. The same procedure on flattened 9×9 observed pixel frames gives a raw-pixel readout control. Use fixed seeds from `data.py`. Test and shift each use their first 128 rows. All fusion weights use only the first 96 calibration rows.
4. The equal-label experiment refits the Qwen triplet readout on exactly those 256 training episodes using `text_probe.ridge_lut`. Alternative telemetry encodings use coordinate-position one-hot, triplet-identity one-hot, or the same normalized Qwen kernel with a fixed row-and-column permutation across triplets. These control kernels follow the Qwen probe's regularization protocol. Pairings use nonnegative least squares with weights summing to one. The code compares axis-specific weights, a common scalar weight, and uniform averaging. A secondary comparison uses the separately fitted 8,192-label Qwen readout.

## Reproduce

Start at the repository root with Python 3.12 and the core requirements installed. The reference CPU run used PyTorch 2.7.1+cpu, Transformers 4.56.2 and NumPy 2.3.5. A bfloat16-capable CPU or GPU is preferable. The full pretrained checkpoint is about 1.3 GB. In a clean environment install the optional packages below and run the commands. The optional fixed-seed random-weight run adds a matched architecture control. The core predictions and Qwen hidden states are included in the release.

```sh
python -m pip install 'torch==2.7.1' 'torchvision==0.22.1' 'transformers==4.56.2'
python extensions/vjepa_forecast.py
python extensions/vjepa_forecast.py --random-control
OPENBLAS_NUM_THREADS=1 python extensions/foundation_fusion.py --text outputs/text_predictions.npz
```

`--checkpoint /path/to/snapshot` accepts a local copy of this pinned checkpoint. The script defaults to two CPU threads and six examples per forward pass. `--device cuda --precision bfloat16` runs inference using a compatible GPU. Different devices and BLAS implementations can change the last digits. Without running any new inference, `foundation_fusion.py` reconstructs the fusion and its paired intervals from the accompanying arrays.

## Output conventions

- `artifacts/foundation/vjepa_run.json` records the checkpoint, inference settings, and empirical MSEs. `vjepa_predictions.npz` includes both readouts for every transfer split. `vjepa_readouts.npz` contains the two fitted heads. Filenames prefixed with `vjepa_random` use a fresh initialization with seed 41071.
- `foundation_fusion.json` contains the methods, component weights, individual coordinate metrics, and per-comparison uncertainty. `foundation_{split}.csv.gz` contains predictions and targets keyed by the public split row index; `foundation_matched_luts.npz` records the refitted text lookup tables.
- Paired gains equal comparison MSE minus candidate MSE, so positive values favor the candidate. Intervals are pointwise percentile intervals from 2,000 paired episode bootstrap samples conditional on these fitted models and calibration weights. The split designated `shift` changes the observation-error law; its 128 episodes are independent of the IID test episodes. The sample distributions can differ in difficulty because of Monte Carlo variation.

## Measured transfer results

The following means average squared coordinate error across x and y. The equal-budget rows use 256 common readout-training episodes. All axis-specific blends were frozen after calibration.

| 256-label configuration | IID MSE (128) | Noise-shift MSE (128) |
|---|---:|---:|
| Fixed random V-JEPA forecast latent | 6.580 | 5.259 |
| Pretrained V-JEPA forecast latent | 4.836 | 3.814 |
| Pretrained V-JEPA last-observed latent | 3.931 | 2.903 |
| Qwen telemetry readout | 2.531 | 2.550 |
| Predicted video latent + Qwen, equal weights | 3.087 | 2.299 |
| Predicted video latent + Qwen, shared scalar weight | 2.568 | 2.298 |
| Predicted video latent + Qwen, axis weights | 2.491 | 1.840 |
| Last-observed video latent + Qwen, axis weights | 2.138 | 1.502 |
| Raw pixels + numeric telemetry position-one-hot, axis weights | **1.308** | **1.457** |

V-JEPA's future-token forecast improved over its fixed random initialization (IID paired MSE gain 1.744, 95% interval [0.995, 2.500], shift 1.444 [0.612, 2.277]). In a pair with Qwen, calibration gave the pretrained video forecast 46.8% weight on x and 0% on y. The resulting IID gain over Qwen alone was 0.040 [−0.182, 0.258]. Shifted-test gain was 0.711 [0.407, 1.033]. Numeric and pixel controls trained with the same labels surpassed the video/text pair on both splits. That result makes the distinction between complementary observations and a special benefit from a large pretrained collective measurable in this setting.
