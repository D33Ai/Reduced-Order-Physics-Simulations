# Transfer from a Moving MNIST video predictor

The public Keras Moving MNIST checkpoint provides a second pretrained video family. Its stacked ConvLSTM cells forecast images by tracking handwritten digits. This experiment asks whether its frozen video filters transfer to a smaller grid showing a single synthetic puck. The authors of the checkpoint selected the architecture and trained it independently of this study. The [public model card](https://huggingface.co/keras-io/conv-lstm) lists CC0 1.0, credits Amogh Joshi and identifies the training dataset. Its [Keras training example](https://keras.io/examples/vision/conv_lstm/) explains the shifting of frame targets.

## Reproduce

In an environment with the study's base requirements, TensorFlow CPU 2.18.1 and huggingface_hub installed, run the following from the repository root. The directory named in the example contains the externally downloaded weights.

```bash
hf download keras-io/conv-lstm --revision 7a53071303fb1783846025b31d279e06bd6f9a6b --local-dir /tmp/puck-convlstm
OPENBLAS_NUM_THREADS=1 python extensions/second_world.py --checkpoint /tmp/puck-convlstm
OPENBLAS_NUM_THREADS=1 python extensions/second_world_matched.py
```

The script checks the SHA-256 digests of the original model graph, index and tensor shard. It uses 746,689 frozen scalar parameters and batch-normalization statistics combined. The three learned recurrent layers and their image-output head run on a nearest-neighbor enlargement from the 9 × 9 grid to 18 × 18. The native checkpoint expects 64 × 64 images. The implementation applies the same spatial convolution weights at the smaller shape. At native resolution it verifies its rollout on one training-prefix track against the unmodified SavedModel's three consecutive next-frame calls. The largest pixel difference was 3.58 × 10⁻⁷. At step one the network takes the entire three-frame observation. Its next two steps each consume its own predicted image. No measured future frame enters inference.

For transfer, a linear ridge model estimates the endpoint from the pixels in the third generated frame. Each video readout sees 256 training labels. Three controls receive exactly those same labels and use the same ridge penalty rule: the final observed frame, all three observed frames, and the third frame from the same architecture reset to a fixed random initialization (seed 58117). We also calculate the uncalibrated intensity-weighted centroid of the third predicted frame. All analyses use the same first 96 calibration, 128 IID test and 128 shifted test episodes as the other transferred video model.

The matched analysis refits the original Qwen embedding lookup on the same 256 training labels, then fits the coordinate-specific mixture on the calibration episodes. It archives individual per-episode forecasts in `artifacts/foundation/second_world_matched_predictions.npz`. The separately recorded higher-supervision text comparison in `second_world.json` uses 8,192 labels for Qwen's readout.

| MSE in grid cells squared | IID | Increased weak-sensor noise |
| --- | ---: | ---: |
| Random ConvLSTM rollout + ridge | 6.672 | 5.487 |
| Final observed image + ridge | 6.793 | 5.370 |
| All three observed images + ridge | 5.510 | 4.027 |
| Pretrained ConvLSTM third image + raw centroid | 5.584 | 4.667 |
| Pretrained ConvLSTM third image + ridge | 3.676 | 2.814 |
| Qwen, 256-label readout | 2.531 | 2.550 |
| Qwen + all three observed images | 2.242 | 1.898 |
| Qwen + pretrained ConvLSTM | 1.501 | 1.420 |

The trained image readout benefited from transfer relative to one randomly initialized network and both linear raw-observation controls on the sampled episodes. The aggregate MSEs on the shifted and IID tests come from separate finite samples. The lower shifted MSE for the video member alone does not establish improved robustness. The small numbers of cases, single independent video initialization control, single source checkpoint and domain/resolution change limit generalization. The comparison isolates transfer from this checkpoint under the released protocol, but cannot distinguish whether the benefit came specifically from forecasting motion or from other learned visual features.
