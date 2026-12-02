# Triangulating a Neural Forecast

**Can we tell how a neural network got a particular answer? Do language and world models predict better when they share evidence?** This experiment follows a puck on a reflecting grid. A noisy camera and a noisy telemetry stream each observe the same puck three times. The simulator supplies the real destination. Frozen networks supply their own answers, including their mistakes. Those two reference points let reviewers test physical accuracy and explanation fidelity separately.

**Kellar A. Moore**, author, D33 AI · **Troy Hamner**, contributor, D33 AI · **ChatGPT**, research assistant. Public preprint dated December 2, 2026.

[Read the nine-page scientific whitepaper (PDF)](paper/Triangulating_a_Neural_Forecast.pdf) · [Machine-readable results](artifacts/) · [External checkpoint survey](MODEL_SURVEY.md) · [Audit and known limitations](REVIEW_NOTES.md)

![Three noisy observations and the final position on one held-out puck trajectory](paper/figures/task.svg)

## Findings

1. **Geometry recovered part of a network's answer.** Three signed differences of squared distances to four answer-informed landmarks explained 76.8–93.4% of held-out variation in the outputs of nine CNN, recurrent and feedforward networks. The feature directions use labeled calibration outputs. A worked example reconstructs an incorrect destination, separating fidelity to the network from accuracy about the puck. [Hidden-state results](artifacts/geometry.json)
2. **We traced exactly how one CNN changed its forecast.** Moving a pixel in each of three frames changed the horizontal forecast by +0.980, +0.098 and −1.159 cells in one example. Cancellation left a net change of −0.082. Across 256 edits, contributions summed to the observed change within 4.33 × 10⁻¹⁵ cells in double precision. Two valid attribution paths identified different leading frames in 57 of 254 comparable edits. [Per-edit path audit](artifacts/path_audit.json)
3. **Text and video predictions complemented each other.** Five pretrained candidates improved on their strongest calibration-selected individual. The selected OLMo–ConvLSTM pair won on nominal data; the larger pool won under heavier noise. Qwen received zero weight in that pool. The raw language models' direct answers all scored worse than predicting the grid center on the nominal split. [Matched five-model panel](artifacts/foundation/five_model_panel.json) · [Direct answers](outputs/text_direct_comparison.json)
4. **A simpler use of geometry was stronger.** A numeric estimator using the distance between neighboring three-reading tracks scored 0.154 nominal MSE compared with 1.066 for the pretrained pool. It used the same sensors and 256 labeled training episodes. A separate reliability reversal made the task-trained coordinate-wise ensemble worse than uniform averaging. The results support complementary evidence under a known sensor arrangement. A claim of general physical understanding remains open. [Matched control](artifacts/foundation/equal_information.json) · [Reliability reversal](artifacts/swap_stress.json)
5. **Held-out path combinations provide a harder test.** A follow-up trained the three task-specific architectures from scratch on 160 clean joint paths, calibrated on 32 others and tested on the remaining 64. On seed 11 the CNN–world pair scored 0.1291 versus 0.2185 for the equally informed MLP. Every one-axis path occurred during training. The test isolates recombination of known motions under the same reflection law. [Path-disjoint protocol](extensions/heldout_paths.md) · [All three seeds](artifacts/heldout_paths.json)

## Matched pretrained comparison

Three frozen text checkpoints supplied supervised readouts of their telemetry representations. Meta V-JEPA 2 supplied a readout of predicted future visual tokens. The Moving MNIST ConvLSTM supplied a readout of its third generated frame. All five readouts saw the same 256 labeled episodes. We fitted fusion weights and selected the individual and mixed pair on 96 calibration episodes. Table entries are mean squared coordinate errors (cells²) on the same 128 episodes per column. Lower is better. The noisier split widens only the weak axes' observation errors.

| Method | Nominal test | More sensor noise |
| --- | ---: | ---: |
| OLMo 2, calibration-selected strongest single | 1.712 | 2.156 |
| Selected OLMo 2 + ConvLSTM | **0.990** | 1.047 |
| Pool drawn from all five pretrained checkpoints | 1.066 | **0.926** |
| Exact-track numeric lookup, both sensors | 0.920 | 0.822 |
| Distance-smoothed numeric lookup, both sensors | **0.154** | **0.093** |
| Known simulator and noise laws | 0.039 | 0.017 |

The five-model pool reduced MSE relative to the single model by 0.646 (paired 95% interval 0.352–0.956) and 1.230 (0.756–1.778). Under nominal noise the two-model pair improved on the pool by 0.077 (0.017–0.139). These are episode-level intervals conditional on fitted parameters and this generator. The models form a calibrated ensemble and do not exchange messages. The paper distinguishes last-layer geometry, an exact CNN computation, prediction by a surrogate, and generalization to unseen path combinations.

## Reproduce from this study directory

The published directories include checkpoints, representation caches and row-level predictions. Python 3.12 was used for the core experiments. No accounts, network access, external model weights or GPU are needed for replay once the base packages are installed.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python models.py --replay
python text_probe.py fit --name qwen --output outputs
python text_probe.py fit --name smol --output outputs/smol
python text_probe.py fit --name olmo --output outputs/olmo
python eval.py --text-predictions outputs/text_predictions.npz --text-controls outputs/text_control_predictions.npz
python geometry.py
python path_audit.py
python swap_stress.py --text-lut outputs/text_lut.npz
python extensions/five_model_panel.py
python extensions/equal_information.py
python extensions/text_geometry.py
python extensions/direct_answers.py
python review_checks.py
```

To train the nine core networks from scratch, run `python models.py`. To refit the clean-path-disjoint experiment, run `python extensions/heldout_paths.py`. Run these single-process scripts sequentially in the same working tree because some update shared prediction archives. To inspect pristine release hashes, run `sha256sum -c SHA256SUMS` before replaying or retraining.

## Review map

| Review question | Entry points |
| --- | --- |
| What are the physics, noise and split seeds? | [Data protocol](PROTOCOL.md), [synthetic generator](data.py) |
| How were the CNN, MLP and recurrent world model trained? | [Training and numerical audit](MODEL_CARD.md), [implementation](models.py) |
| What did the geometric features measure? | [Landmark analysis](geometry.py), [path integration](path_audit.py), [signed per-edit results](artifacts/path_audit.json) |
| What did each language model actually return? | [Text setup, exact revisions and prompts](TEXT_MODELS.md), [hidden states and original constrained-generation receipts](outputs/) |
| How do I rerun the pretrained video inference? | [V-JEPA protocol and commands](extensions/vjepa.md), [ConvLSTM protocol and commands](extensions/second_world.md) |
| What failed and what data overlap? | [Evaluation and nulls](EVALUATION.md), [data overlap and finite-population Bayes risk](REVIEW_NOTES.md) |
| Can I inspect the paper or figures? | [Manuscript source](paper/manuscript.html), [figure generator](paper/figures.py). To regenerate the PDF, run `weasyprint paper/manuscript.html paper/Triangulating_a_Neural_Forecast.pdf` from the study directory. |

The repository license covers the study release. External checkpoint terms are linked individually. The package redistributes study outputs and small task-trained weights. The pretrained publishers' weight files are retrieved separately to repeat original inference.
