# Trained neural models

The three models in `models.py` train from random initializations on the same 8,192 episodes. A common grid-coordinate unit permits direct endpoint comparisons. The two specialists deliberately receive complementary sensors. The joint-input feedforward baseline measures how well one network can use all observations.

| Model | Input | Trainable architecture | Loss target | Parameters | Epochs |
| --- | --- | --- | --- | ---: | ---: |
| CNN | Three 9 × 9 one-hot image frames as channels | Twelve learned 3 × 3 spatial filters, unit padding, stride two, ReLU, flatten, 64-unit ReLU, linear two-coordinate head | Clean t = 5 endpoint | 19,730 | 48 |
| World | Six telemetry coordinates, individually one-hot encoded in nine categories | 80-unit tanh encoder, shared 80-unit recurrent transition, shared linear position head | Equal mean square error on clean positions at t = 3, 4, 5 | 11,202 | 64 |
| Joint MLP | Both three-frame position tracks, using 108 one-hot inputs | 96- and 64-unit ReLU layers, linear two-coordinate head | Clean t = 5 endpoint | 16,802 | 56 |

Training normalizes coordinates using q/4−1. All models optimize mean squared error with Adam, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, and batch size 128. Epoch e uses learning rate 0.001 × [0.2 + 0.4 × (1 + cos(πe/E))], where e runs from 0 to E−1. Shuffling and initialization use NumPy's default random generator independently for each training seed (11, 29, 47). No stopping or parameter updates use the calibration or test sets. Predictions are denormalized and clipped to the grid only for readout. The transition feeds back the unclipped normalized prediction, exactly as during training.

For the world model, an observed history x sets h₃ = tanh(xWₑ + bₑ). At s = 3, 4, 5, the shared readout produces pₛ = hₛWₒ + bₒ. The next state is hₛ₊₁ = tanh(hₛWₕ + pₛWₚ + bₕ). At inference, all three positions come from this single open-loop rollout. No future observations enter the recurrence. This small, deterministic world model forecasts positions on the simulated grid. It has no action input, video decoder, or external pretraining.

## Replay

From the study directory run `python models.py` to train the nine released models. Run `python models.py --replay` to regenerate predictions using their saved weights. Training arguments also accept a subset, for example `python models.py --models cnn --seeds 11`. Each training process writes shared prediction tables. Run one process at a time per artifact directory.

`artifacts/weights/{model}_{seed}.npz` contains plain NumPy tensors. The three split archives in `artifacts/predictions` contain endpoint arrays of shape (episode, 2) for all nine fits, and arrays `world_rollout_{seed}` of shape (episode, 3, 2). Axis order is (x, y). `models.predict` can replay a frozen model on new observed histories or sensor perturbations. `models.forward` also exposes hidden activations. The test suite checks channel isolation, finite differences of the weight gradients and the world model's self-fed recurrence.

These models share a generator, labeled outcome distribution and a limited set of possible physical trajectories. Agreement between several members can reflect those shared conditions. The joint MLP uses both sensors directly, while the CNN and world model each have one. The coordinate-level fusion comparison consequently mixes architectural diversity with access to complementary measurements.

## Exact CNN sensor-edit audit

`python path_audit.py` analyzes the first 64 independently drawn IID test episodes for all four visual sensor edits (x or y, ±1 cell). It evaluates the released seed-11 CNN in double precision. For each original and edited pair, it linearly crossfades the three old rasters into the three new rasters. Each ReLU sign change and each output clipping threshold crossing splits the path into intervals within which the mapping is affine. Integrating the signed gradient in six directions (old pixel fades out, new pixel fades in, for each of three frames) gives additive x and y contributions. Unchanged pixels have zero attribution. The continuous path includes partially lit pixels that the discrete sensor never generates. The alternate path changes each whole frame in chronological order, measuring the three consecutive output changes.

For all 256 edits, the maximum coordinate discrepancy between the sum of the six contributions and the observed prediction change was 4.33 × 10⁻¹⁵ grid cells. The median path crossed 49 affine intervals. Of the 254 edits with unique largest frame contribution under both paths (Euclidean norm, tie tolerance 10⁻⁹), the selected frame differed in 57. Thus either path can exactly account for a particular prediction change, and their feature rankings can differ. Episode 0 illustrates cancellation: shifting all three visual x readings down by one produced three x contributions of +0.980, +0.098 and −1.159 cells on the simultaneous path. The net change was −0.082 cells. These allocations are about the specific model and edit. They depend on baseline and path. Numerical completeness follows from the piecewise-affine architecture, and indicates successful accounting. It does not establish that an inferred semantic cause explains an individual neuron or a language model.

`artifacts/path_audit.json` records each pair of outputs, both paths' allocations and the number of linear intervals. A test independently estimates all six simultaneous-path contributions by finite differences and midpoint quadrature for one test edit. The method follows integrated gradients ([Sundararajan et al., 2017](https://proceedings.mlr.press/v70/sundararajan17a.html)) and exact line segmentation for piecewise-linear networks ([Sotoudeh & Thakur, 2019](https://arxiv.org/abs/1908.06214)).
