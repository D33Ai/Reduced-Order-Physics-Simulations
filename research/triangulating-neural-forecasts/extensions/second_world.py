"""Forecast the grid with the pinned, pretrained Keras Moving-MNIST ConvLSTM.

Download the original SavedModel with huggingface_hub.snapshot_download; pass
its folder to --checkpoint. TensorFlow 2.18.1 CPU reproduces this run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import load, render
from eval import Bootstrap, blend, fit_weights, losses, metric

MODEL = "keras-io/conv-lstm"
REVISION = "7a53071303fb1783846025b31d279e06bd6f9a6b"
SIZES = dict(train=256, cal=96, test=128, shift=128)


def forecast_fn(params):
    """Apply the frozen cell kernels recurrently; spatial dimensions are dynamic."""
    def conv(img, k):
        return tf.nn.conv2d(img, k, strides=1, padding="SAME")

    def lookup(prefix, part):
        key = prefix + "/" + part
        return params[key] if key in params else params[prefix + "/conv_lstm_cell/" + part]

    def cell(prefix, x, h, c):
        z = conv(x, lookup(prefix, "kernel")) + conv(h, lookup(prefix, "recurrent_kernel"))
        i, f, g, o = tf.split(z + lookup(prefix, "bias"), 4, axis=-1)
        def gate(v):
            return tf.clip_by_value(0.2 * v + 0.5, 0.0, 1.0)
        next_c = gate(f) * c + gate(i) * tf.nn.relu(g)
        return gate(o) * tf.nn.relu(next_c), next_c

    def norm(prefix, x):
        return tf.nn.batch_normalization(x, params[prefix + "/moving_mean"],
                                         params[prefix + "/moving_variance"],
                                         params[prefix + "/beta"], params[prefix + "/gamma"], 0.001)

    @tf.function(reduce_retracing=True)
    def run(images):
        # The last layer is a time-symmetric, zero-padded 3-D convolution. For the
        # final time index of an observed prefix, only two kernel planes contribute.
        k, b = params["conv3d/kernel"], params["conv3d/bias"]
        zero = tf.zeros(tf.concat([tf.shape(images)[:1], tf.shape(images)[2:4], [64]], axis=0))
        h, c = [zero]*3, [zero]*3
        predictions = []
        for t in range(5):
            x = images[:, t] if t < 3 else predictions[-1]
            prev_top = h[-1]
            for i, prefix in enumerate(("conv_lstm2d", "conv_lstm2d_1", "conv_lstm2d_2")):
                h[i], c[i] = cell(prefix, x, h[i], c[i])
                x = norm(("batch_normalization", "batch_normalization_1")[i], h[i]) if i < 2 else h[i]
            if t >= 2:
                predictions.append(tf.sigmoid(conv(prev_top, k[0]) + conv(h[-1], k[1]) + b))
        return tf.stack(predictions, axis=1)
    return run


def reinitialize(params, seed):
    """Independent random start with the source configuration's initializer families."""
    reset = {}
    for j, (key, value) in enumerate(params.items()):
        shape = tuple(value.shape)
        if key.endswith("/recurrent_kernel"):
            a = tf.keras.initializers.Orthogonal(seed=seed+j)(shape)
        elif key.endswith("/kernel"):
            a = tf.keras.initializers.GlorotUniform(seed=seed+j)(shape)
        elif key.endswith(("/gamma", "/moving_variance")):
            a = tf.ones(shape)
        elif key.endswith("/bias") and "conv_lstm" in key:
            v = np.zeros(shape, np.float32)
            v[64:128] = 1   # Keras unit_forget_bias on the second gate
            a = tf.constant(v)
        else:
            a = tf.zeros(shape)
        reset[key] = a
    return reset


def ridge(x, y):
    x, y = x.astype(float), y.astype(float)
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    xc = x-xm
    gram = xc @ xc.T
    gram.flat[::len(x)+1] += 0.03*np.diag(gram).mean()
    w = xc.T @ np.linalg.solve(gram, y-ym)
    return w, ym-xm@w


def run(args):
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    digests = {
        "saved_model.pb": "6a0eb6039b2ba8b67b02b779e7fdb5e55c7d3692d50473cd13420c929aa294d8",
        "variables/variables.index": "a33bcb2722bb0a0633d224f1fc4fc72f338293fae9bd7a534dc042a1d5bd9aa6",
        "variables/variables.data-00000-of-00001": "d68cd888637d233d5065636e86e4976372f963e3add7cf19c105836fbb0d2d12",
    }
    for name, expected in digests.items():
        if hashlib.sha256((args.checkpoint/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint digest differs for {name}")
    native = tf.saved_model.load(str(args.checkpoint))
    params = {v.name.split(":")[0]: tf.constant(v.numpy()) for v in native.variables}
    fn = forecast_fn(params)
    random_fn = forecast_fn(reinitialize(params, 58117))
    def imgs(track, size):
        n = len(track)
        x = tf.reshape(tf.convert_to_tensor(render(track)), [-1,9,9,1])
        return tf.reshape(tf.image.resize(x, [size,size], method="nearest"), [n,3,size,size,1])
    # Check the equations against the original native 64x64 SavedModel graph on
    # consecutive autoregressive calls, including its observed-frame boundary.
    inp = imgs(load("train", 1)["visual"],64)
    exact = fn(inp).numpy()
    signature = native.signatures["serving_default"]
    diffs = []
    for t in range(3):
        next_image = next(iter(signature(inp).values()))[:, -1:]
        diffs.append(float(np.abs(next_image.numpy()[:,0] - exact[:,t]).max()))
        inp = tf.concat([inp, next_image], axis=1)
    if max(diffs) > 1e-4:
        raise ValueError(f"Public checkpoint native equivalence failed: {diffs}")
    print("native spatial/temporal graph check",diffs,flush=True)
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    predictions, targets, metrics, readouts = {}, {}, {}, {}
    text = np.load(args.text,allow_pickle=False)
    for split,n in SIZES.items():
        batch = load(split,n)
        parts, random_parts = [], []
        for lo in range(0,n,args.batch):
            observed = imgs(batch["visual"][lo:lo+args.batch],args.side)
            parts.append(fn(observed)[:, -1, ..., 0].numpy())
            random_parts.append(random_fn(observed)[:, -1, ..., 0].numpy())
        maps = np.vstack(parts)
        targets[split] = batch["future"][:,-1]
        obs = render(batch["visual"])
        for name, feat in (("image_readout", maps), ("random_rollout", np.vstack(random_parts)),
                           ("last_observed", obs[:,-1]), ("all_observed", obs)):
            raw = feat.reshape(n,-1)
            if split == "train":
                w,b = ridge(raw,targets[split])
                readouts[name] = (w,b)
            w,b = readouts[name]
            predictions[split+"_"+name] = np.clip(raw@w+b,0,8)
        coord = (np.arange(args.side)+0.5)*9/args.side-0.5
        mass = maps.sum((1,2))
        center = np.stack((maps.sum(1)@coord/mass,maps.sum(2)@coord/mass),axis=1)
        predictions[split+"_centroid"] = np.clip(center,0,8)
        print(split,"readout MSE",np.mean((predictions[split+"_image_readout"]-targets[split])**2),flush=True)
    np.savez_compressed(out/"second_world_readout.npz",
                        **{k+"_"+v:data for k,values in readouts.items() for v,data in zip(("w","b"),values)})
    keys = ["image_readout", "qwen"]
    for split in ["cal","test","shift"]:
        predictions[split+"_qwen"] = text[split][:SIZES[split]]
    weights = fit_weights(np.stack([predictions["cal_"+k] for k in keys],-1),targets["cal"])
    contrasts = {}
    strongest = min(keys,key=lambda k:float(losses(predictions["cal_"+k],targets["cal"]).mean()))
    for split in ["cal","test","shift"]:
        predictions[split+"_pair"] = blend([predictions[split+"_"+k] for k in keys],weights)
        metrics[split] = {k: metric(predictions[split+"_"+k],targets[split]) for k in keys+["centroid","pair","random_rollout","last_observed","all_observed"]}
        if split != "cal":
            gains = losses(predictions[split+"_"+strongest],targets[split])-losses(predictions[split+"_pair"],targets[split])
            contrasts[split] = Bootstrap(len(gains), 46811+int(split=="shift")).mean(gains)
    np.savez_compressed(out/"second_world_predictions.npz",**predictions)
    result={"model":MODEL,"revision":REVISION,"native_grid":64,"adapted_grid":args.side,
            "parameters":sum(int(tf.size(t)) for t in params.values()),
            "input":"nearest-neighbor resized visual puck raster, three observed frames",
            "readout":"ridge on third self-fed predicted image; .03 times mean squared centered row norm",
            "zero_shot_readout":"intensity centroid of the last generated grayscale frame",
            "neural_control":"seed 58117 with independent per-layer Glorot, orthogonal recurrent kernels, unit forget bias, fresh batchnorm",
            "ridge_controls":"raw final frame only, raw full three-frame history, and output of random rollout; identical 256 labels and regularization formula",
            "qwen_readout_train_n":8192,
            "train_cal_test_shift":list(SIZES.values()),"tensorflow_version":tf.__version__,
            "native_matches_three_rollouts_max_abs_per_step":diffs,
            "weights_xy":weights.tolist(),"calibration_best_single":strongest,
            "metrics":metrics,"paired_mse_gain_best_single_minus_pair":contrasts}
    (out/"second_world.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(contrasts),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--output",default=Path("artifacts/foundation"),type=Path)
    parser.add_argument("--text",default=Path("outputs/text_predictions.npz"),type=Path)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--side",type=int,default=18)
    run(parser.parse_args())
