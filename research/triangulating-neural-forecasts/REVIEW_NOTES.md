# Review notes and independent checks

This implementation audit used only the released synthetic-study code, predictions and generated observations. It is an internal cross-check for external reviewers. Run `OPENBLAS_NUM_THREADS=1 python review_checks.py` from the repository root to repeat the trajectory-overlap counts, exact population integration and reconstruction of the core forecast metrics.

## What is held out?

For the original, unrestricted benchmark, the data generator uses separate fixed seeds for training, calibration, nominal evaluation and shifted evaluation. Every split uses the same reflecting grid. The 8,192 training episodes contain all 256 distinct clean six-frame paths, and every held-out clean path consequently appears in training. Most held-out episodes have new **paired** sensor measurements. Individual sensors, especially the three-symbol prompts used by the language readouts, repeat much more frequently.

| Held-out history matching at least one training history | Nominal (2,048) | Shifted (2,048) |
| --- | ---: | ---: |
| Entire six-frame physical trajectory | 2,048 | 2,048 |
| Complete pair of observed visual and telemetry tracks | 15 | 4 |
| Visual track alone (six integer readings) | 1,079 | 986 |
| Telemetry track alone (six integer readings) | 1,102 | 986 |
| Telemetry x alone (three readings) | 2,037 | 1,966 |
| Telemetry y alone (three readings) | 2,041 | 2,045 |

These are matching **episode** counts, including repeated cases, and do not imply train/test file reuse. Lookup performance is a substantive reference for the text arm. Extending this dataset by drawing more episodes increases coverage of noise realizations. The separate [held-out trajectory experiment](extensions/heldout_paths.md) retrains the purpose-built networks on disjoint joint-path sets and tests the narrower question of composing familiar one-dimensional motions in an unseen pair. Claims about new physical rules require a different design.

## Physics and sample variation

An independent direct step simulator enumerated all 18 initial states on each axis. For each state we computed the probabilities of all 729 possible three-reading tracks under each sensor's law, including probability mass clipped at the walls. The paired observation space has 729² entries per axis. Each state's product of sensor probabilities was weighted by its uniform prior. Integration gives the **population** squared-error risk of the posterior mean. Axis symmetry makes this the expected MSE averaged across x and y.

| Both sensors, MSE in grid cells² | Nominal | Shifted weak-axis law |
| --- | ---: | ---: |
| Exact population Bayes risk | 0.01324713 | 0.01700577 |
| Realized Bayes risk, 2,048 held-out episodes | 0.01809113 | 0.01432625 |
| Standard error of realized mean, from episode losses | 0.00503645 | 0.00445414 |

Independent reconstruction recovered the released two-sensor oracle endpoint on every held-out row within 0.0000001 grid cell after rounding in the CSV. Ground-truth coordinates and reported MSE were rechecked for the seed-11 CNN, world model, joint MLP and coordinate-weighted committee. The shift changes only the weak sensor axes. The nominal and shifted test episodes are independent draws. The realized Bayes errors happen to reverse the population ordering. A lower observed committee MSE on the shifted split therefore does not establish that greater measurement noise is beneficial.

## Input boundaries, controls and inference

- In the three trained networks, feature preparation accepts observed visual/telemetry arrays only. The world model gets the three past readings and rolls forward, using clean future positions as supervised training targets. The model's intermediate position output is an affine function of its hidden state. Its reinjection can be absorbed algebraically into the recurrent weight matrix and bias. The architecture establishes a recurrent forecast, while physically meaningful feedback is a separate hypothesis.
- In the frozen text-representation arm, the hidden-feature cache covers every three-symbol track, independent of its target. The scalar readouts use training labels. Test targets appear in scoring. Precomputing the complete feature dictionary is practical because only 729 prompts per model are possible. A supervised decoder answers a different question from a prompted model predicting one digit with no task-specific readout.
- In the V-JEPA extension, only three observed visual rasters enter the encoder. The predictor receives temporal/spatial **indices** for the desired future and does not receive a future frame. The ConvLSTM extension feeds back its own predicted frames. The task-trained endpoint readouts and calibrations use different splits. The 96 calibration and 128 evaluation cases per regime in the small foundation arms are prefixes of the corresponding larger splits, not independent replications of the core study. We separately recomputed the published encoder/predictor MSEs, ConvLSTM controls and matched-label ConvLSTM/text scores from their saved predictions and regenerated targets on each of those prefixes. The full- versus matched-label results use different amounts of supervised data.
- Complementarity is built in. Each stream has a reliable axis, and the linear fusion is allowed to learn separate weights on the labeled calibration set. Switching the identities of the streams' good axes invalidates that shortcut. Results with the existing allocation primarily measure calibration of complementary sensory evidence. A joint-input MLP, shared scalar mixture, random/lookup controls and a physics oracle delimit how much performance is specific to the model combination. All methods see the same physical task, so agreement is correlated evidence.
- For representation geometry, calibration model outputs determine anchor labels, then different calibration examples fit a readout. Recovery on unseen rows measures a supervised explanation of a **model prediction**. Squared-distance differences reduce algebraically to linear projections. High recovery alone leaves many possible internal algorithms compatible with the observations. Exact integrated changes for the piecewise-linear CNN account for a specific input edit along a specified path. The path contains image intensities outside the discrete sensor alphabet and changing the path can change the attribution.
- Episode-bootstrap intervals are conditional on these fitted checkpoints, calibration fits, held-out environment and analytic choices. The shared episode indices must be kept paired across methods, and the four edits for each episode must remain together. Seed repetitions assess limited training variability; they do not expand the distinct world population. Multiple scored hypotheses and exploratory comparisons increase the chance of apparent positive results. These findings do not establish open-ended language reasoning, a general world model, collective understanding, or a ranking across all available pretrained models.

## Adaptive fusion follow-up

On the same 2,048 fully reversed episodes, the published fixed blend scored 2.7269 cells squared. Reweighting its two forecasts from previously resolved endpoints scored 0.6927. Running the frozen pair on both sensor assignments and blending the two results from the current readings scored 0.2027. Under nominal wiring the fixed blend scored 0.1436 and current-reading routing scored 0.2027. The same routing score across the matched nominal and reversed cases follows from symmetry. Exchanging both streams exchanges both candidate predictions and their weights. [Core scores](adaptive_fusion/results/summary.json)

With a persistent full reversal on 24 fresh streams, routing from current and past readings reduced MSE by 2.501 cells squared relative to the fixed blend (paired 95% interval 2.400 to 2.606). When wiring varied independently across episodes, history increased error from 0.1543 to 0.1956 relative to current readings alone. The intervals resample complete streams and describe variation over new sensor draws and paths within this simulator. The original models and reliability table were fitted once. [Per-stream scores](adaptive_fusion/results/fresh_stream_scores.csv)

A single-axis exchange exposed a limit of the two-assignment router. Under a persistent single-axis exchange on the fresh streams, history-based routing scored 1.0745. A four-assignment router designed after this failure scored 0.1417. Under a persistent full exchange, the four-assignment router cost 0.0159 cells squared against the two-assignment router. The two ports here both carry integer coordinate tracks in a shared frame, so each model can process either assignment. Performance under different sensor formats, continuous drift, or new motion laws remains unmeasured. The gated forecasts use empirical track frequencies with unverified probability calibration. The conclusions concern the task-trained CNN and recurrent model. [Per-axis stress results](adaptive_fusion/results/axis_routing.json)
