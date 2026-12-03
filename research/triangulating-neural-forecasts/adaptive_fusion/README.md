# Adaptive fusion under reversed sensor reliability

This follow-up keeps the simulator, seed-11 CNN, recurrent world model and nominal fusion weights from *Triangulating a Neural Forecast*. The camera usually provides more accurate horizontal positions, and telemetry usually provides more accurate vertical positions. Exchanging their observations preserves the puck trajectory and changes which model receives each reliable coordinate.

## Results

Across 24 fresh streams under sustained reversal, routing the current input readings scored 0.1543 cells² versus 0.7066 for reweighting the two original forecasts. Both gates inferred reliability from the same readings. The 78.2% relative reduction corresponds to a paired difference of 0.5522 cells² (95% interval 0.5312–0.5731). [Figure](figures/routing_results.svg) · [Figure source](figures/make_figure.py)

On the original 2,048 episodes with both sensor streams exchanged, frozen fusion scored 2.7269 mean squared coordinate error. Refitting the final weights on 32 previously resolved episodes reduced error to 0.6927. Choosing how to route the raw observations using the current episode scored 0.2027. When the reversal persisted, routing with current and earlier observations scored 0.1633. Restoring the known wiring for the frozen networks scored 0.1436. Scores are in squared grid cells, with lower values indicating better forecasts.

| Method on 24 fresh streams | Nominal | Full reversal | Horizontal reversal only | Vertical reversal only | Whole streams exchanged independently per episode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen fusion | 0.1237 | 2.6267 | 1.2943 | 1.4827 | 1.4231 |
| Fit output weights on the last 32 outcomes | 0.1304 | 0.7348 | 0.3212 | 0.4614 | 1.0262 |
| Route whole inputs using current observations | 0.1543 | 0.1543 | 1.0374 | 1.0374 | 0.1543 |
| Route whole inputs using current and previous observations | 0.1258 | 0.1258 | 1.0745 | 1.0745 | 0.1956 |
| Route each axis using current and previous observations | 0.1417 | 0.1417 | 0.1417 | 0.1417 | 0.3241 |

Each fresh stream contains 256 independent puck episodes. Alternative wirings reuse the same underlying trajectories. With a persistent full reversal, routing whole inputs with history reduced error by 2.501 relative to frozen fusion (95% paired bootstrap interval 2.400–2.606). In the one-axis stress test, both reliable coordinates belong to the same sensor. Routing the axes independently improved on whole-input routing with history by 0.933 (0.875–0.994). Adding the two partial-wiring hypotheses cost 0.016 (0.008–0.024) under persistent full reversal. Equal errors across constant wirings follow from exchanging the candidate forecasts and their corresponding weights on matched data.

## Experimental design

- The routing gate estimates reliable and noisy three-reading track frequencies on 8,192 nominal training episodes. A half-count smooths each of the 729 possible tracks. At prediction time it receives the observed sensor readings. The reported routing weights have no independent probability-calibration test.
- The whole-input gate evaluates the frozen pair under both possible stream assignments. The exploratory per-axis extension evaluates four assignments. Both history filters start at equal odds and use a fixed per-episode switch probability of 1/16. The per-axis extension was designed after examining the partial-swap failure.
- The feedback comparator refits a separate convex output weight per axis from the last 32 resolved episodes. It assumes the previous episode's target is available before the next forecast. A separate output-weight gate interpolates nominal and reversed weights using the current readings, with reversed weights fitted only on the 1,024 calibration episodes.
- The main replay covers persistent nominal and reversed wiring, independent 50% whole-stream swaps, and alternating blocks of 32 episodes. The per-axis extension also covers persistent horizontal-only and vertical-only swaps. Networks and sensor training data are shared across the 24 fresh simulator seeds. Fresh confidence intervals use 5,000 paired resamples of full streams and condition on those fitted models. Continuous sensor drift, sensor dropout and different motion laws remain untested.

## Reproduce from the study directory

With Python 3.12, run these commands from `research/triangulating-neural-forecasts`. All inputs are local to the checkout. Each experiment verifies seven pinned source files before importing the simulator and writes its results into `adaptive_fusion/results/` by default. Pass `--out` to choose a separate results directory for the main experiment or a JSON output path for either extension.

```sh
python -m pip install -r requirements.txt
python adaptive_fusion/verify_source.py
python adaptive_fusion/feedback.py
python adaptive_fusion/run_experiment.py
python adaptive_fusion/partial_swap.py
python adaptive_fusion/axis_routing.py
```

The frozen inputs come from commit `1806584915020d12d000208147c1c064b026673c`. The replay uses NumPy 2.3.5, threadpoolctl 3.6.0 and one BLAS thread. The feedback check verifies delay handling, the rolling fit and unchanged past predictions after future outcomes are altered.

| Result | Contents |
| --- | --- |
| [Main results](results/summary.json) | Original scores, timing around switches, 24-stream means and paired intervals |
| [Original episodes](results/original_episode_losses.csv.gz) | 8,192 paired scenario rows with targets, individual losses and routing weights |
| [Fresh stream scores](results/fresh_stream_scores.csv) | One row per simulator seed and whole-stream scenario |
| [Single-axis failure test](results/partial_swap.json) | Four constant-wiring cases for the original episodes |
| [Per-axis routing results](results/axis_routing.json) | Original, per-stream and aggregate scores for the four-assignment extension |

Read the compressed episode table directly with Python's standard library.

```python
import csv
import gzip

with gzip.open("adaptive_fusion/results/original_episode_losses.csv.gz", "rt", newline="") as f:
    rows = csv.DictReader(f)
    print(next(rows))
```
