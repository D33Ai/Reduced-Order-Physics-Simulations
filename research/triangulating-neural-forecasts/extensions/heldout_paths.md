# Unseen combinations of known motions

The main benchmark's train and test data share all 256 clean physical trajectories. This secondary experiment asks whether the coordinate-weighted committee generalizes to a two-dimensional path whose x and y movements it learned separately, but has never seen together. It retrains the three purpose-built neural networks on the restricted task. Pretrained-model results in the main study use the original splits and do not inherit this finding.

## Exact partition

Each axis has 16 possible six-frame clean paths. Assign a phase from 0 to 15 from the first two true points. If the first step increases, use the initial coordinate. Otherwise use its negative modulo 16. Enumerate both axes independently. With NumPy default_rng seed 128534, draw one permutation of 0…15 for x and then another for y. At each of the 256 combinations, add the two permuted phase indices modulo 8. The exact permutations are also stored in the results JSON. Assign the residue to the following splits.

| Residue | Use | Distinct clean paths | Partners per axis phase | Episodes |
| --- | --- | ---: | ---: | ---: |
| 0–4 | Training | 160 | 10 | 8,192 |
| 5 | Fusion calibration | 32 | 2 | 1,024 |
| 6–7 | Unseen-path evaluation | 64 | 4 | 2,048 |
| 0–4 | Familiar-path evaluation on fresh readings | 160 | 10 | 2,048 |

All 16 x and all 16 y paths occur in every group. All joint paths assigned to a group are actually sampled. The training, calibration and unseen evaluation supports are pairwise disjoint. The familiar comparator uses fresh episodes drawn on the training support. The held-out and familiar cases are disjoint even though both draw from the nominal test generator. The partition uses clean trajectories only for routing rows into groups. Models observe the streams named in their model cards. We skip the first 10,000 original-generator episodes separately in each source RNG split, then retain the first eligible rows in source order. Source row IDs are saved for audit. The conditional physical prior need not have exactly the same marginal frequencies in each group. Wall starts can occur more often than particular interior trajectories.

## Training and evaluation

The CNN, recurrent world model and joint MLP use the original capacities, target horizons, nominal sensor noise, optimizer and epoch budgets. Each network is fitted from scratch. The x and y fusion weights are fit on the 32 disjoint calibration paths. For each seed, the best individual specialist is selected solely on that calibration group. Forecast loss is mean squared cell error averaged over the two axes and all episodes. Bootstrap intervals use 2,000 paired episode resamples, conditioning on the fitted models, sampled path mask and initial training data. An additional sensitivity calculation resamples path groups while retaining their observed episode counts. This second interval reports how much the result changes under reweighting the realized paths; it does not cover new physical laws or unseen partitions.

The held-out test probes compositional transfer across one mask with axis-separable physics and axis-specific sensor quality. Coordinate-wise fusion has a structural advantage on this task. The held-out sets contain no new type of bounce, independent axis dynamics remain known, and all 1D trajectories are familiar. Identical noisy observations with different latent origins can occur across splits.

## Reproduction

Run `OPENBLAS_NUM_THREADS=1 python extensions/heldout_paths.py` from the repository root. Run `python -m unittest discover -s tests -p test_heldout_paths.py` to verify disjointness independently using the literal sequence of six coordinate pairs. The summary includes weights, MSE, confidence intervals and coverage per partition. The compressed predictions include source row, joint-path identifier, ground truth and each model's predictions. A restricted run accepts `--seeds 11`.

