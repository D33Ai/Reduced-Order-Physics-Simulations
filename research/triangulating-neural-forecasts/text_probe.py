"""Frozen Qwen2.5 hidden-state probe for the reflecting-puck telemetry arm.

The input alphabet has only 9**3 scalar tracks. Evaluate the frozen checkpoint
once per track. Fit separate linear heads for x and y on the training episodes.
"""
import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from data import load

MODEL = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
WEIGHT = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
CHECKPOINTS = {
    "qwen": (MODEL, REVISION, WEIGHT, SHA256, 1536),
    "olmo": ("allenai/OLMo-2-0425-1B-Instruct-GGUF",
             "62f8c199538474c3e33ed5d7e0580abd66686a27",
             "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
             "abd8187934a438fbf7cfff0a1de5b9d2793ce913f158794df1951dcba6c93cc6", 2048),
    "smol": ("bartowski/SmolLM2-1.7B-Instruct-GGUF",
             "1f03464768bfcc0319fc50da8ff5fb20b6417ba2",
             "SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
             "77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7", 2048),
}
TEMPLATE = "Track: {a},{b},{c}."
SIZES = {"train": 8192, "cal": 1024, "test": 2048, "shift": 2048}
ALPHA = 0.1
TRACKS = list(itertools.product(range(9), repeat=3))


def track_ids(observations):
    return np.einsum("ntd,t->nd", observations, [81, 9, 1])


def extract(args):
    with open(args.model, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    repo, revision, weight, expected, width = CHECKPOINTS[args.name]
    if digest != expected:
        raise ValueError(f"Unexpected GGUF SHA-256 {digest}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{args.port}"
    command = [
        args.server, "-m", args.model, "--embedding", "--pooling", "last",
        "--host", "127.0.0.1", "--port", str(args.port), "-ngl", "0",
        "-t", str(args.threads), "-tb", str(args.threads), "-c", "4096",
        "-np", "16", "-b", "512", "-ub", "512",
    ]
    tokens = 0
    blocks = []
    cache = Path(tempfile.gettempdir()) / ("puck_probe_" + digest[:16] + "_b12931")
    cache.mkdir(exist_ok=True)
    build = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=True)
    cache = cache / hashlib.sha256((build.stdout+build.stderr+TEMPLATE+str(args.threads)).encode()).hexdigest()[:16]
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-2000:])
                try:
                    with opener.open(url + "/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("Embedding server failed to become healthy")
            for start in range(0, len(TRACKS), 16):
                cached = cache / f"{start:04d}.npz"
                if cached.is_file():
                    with np.load(cached) as saved:
                        blocks.extend(saved["vectors"])
                        tokens += int(saved["tokens"])
                    continue
                prompts = [TEMPLATE.format(a=a, b=b, c=c) for a,b,c in TRACKS[start:start+16]]
                req = urllib.request.Request(
                    url + "/v1/embeddings", data=json.dumps({"input":prompts}).encode(),
                    headers={"Content-Type":"application/json"},
                )
                with opener.open(req, timeout=180) as response:
                    body = json.load(response)
                batch = sorted(body["data"], key=lambda row: row["index"])
                if [row["index"] for row in batch] != list(range(len(prompts))):
                    raise ValueError("Server embedding indices do not match requested order")
                block = np.array([row["embedding"] for row in batch], dtype=np.float32)
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as stream:
                    np.savez_compressed(stream, vectors=block, tokens=body["usage"]["prompt_tokens"])
                Path(stream.name).replace(cached)
                blocks.extend(block)
                tokens += body["usage"]["prompt_tokens"]
                if start % 96 == 0:
                    print(f"Embedded {len(blocks)}/729 tracks", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    states = np.asarray(blocks, dtype=np.float32)
    if states.shape != (729, width) or not np.isfinite(states).all():
        raise ValueError(f"Unexpected embedding array {states.shape}")
    build = subprocess.run([args.server, "--version"], capture_output=True, text=True, check=True)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "text_hidden.npz", states=states)
    provenance = dict(model=repo, revision=revision, gguf=weight, sha256=digest,
                      llama_cpp=(build.stdout + build.stderr).strip(),
                      format=TEMPLATE, hidden_shape=list(states.shape), token_count=int(tokens),
                      pooling="last token; llama.cpp default L2 normalization",
                      threads=args.threads, max_batch=16, quantization="Q4_K_M",
                      supervision="Separate x/y ridge readouts fitted on 8192 training episodes.",
                      input="Each axis uses its own three telemetry readings.")
    (args.output / "text_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")


def ridge_lut(kernel, indices, targets):
    """Dual ridge from repeated labels. Intercept is the training target mean."""
    luts = []
    for axis in range(2):
        idx = indices[:, axis]
        count = np.bincount(idx, minlength=len(kernel))
        seen = np.flatnonzero(count)
        mean = targets[:, axis].mean()
        sums = np.bincount(idx, weights=targets[:,axis]-mean, minlength=len(kernel))
        gram = kernel[np.ix_(seen,seen)] + np.diag(ALPHA/count[seen])
        coef = solve(gram, sums[seen]/count[seen], assume_a="pos")
        luts.append(np.clip(mean + kernel[:,seen]@coef, 0, 8))
    return np.stack(luts, axis=1)


def predict(observations, lut):
    ids = track_ids(observations)
    return lut[ids, np.arange(2)]


def fit(output, name="qwen"):
    states = np.load(output / "text_hidden.npz")["states"].astype(np.float64)
    ids = np.asarray(TRACKS)
    one_hot = np.eye(9)[ids].reshape(729,27)
    # All comparison kernels have unit diagonal.
    permutation = np.random.default_rng(19071).permutation(729)
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    gram = states @ states.T
    kernels = {name:gram, "permuted":gram[np.ix_(permutation,permutation)],
               "position_onehot":one_hot@one_hot.T/3,
               "triplet_onehot":np.eye(729)}
    batches = {name:load(name,n) for name,n in SIZES.items()}
    train = batches["train"]
    train_ids = track_ids(train["telemetry"])
    train_y = train["future"][:,-1]
    luts = {name:ridge_lut(kernel,train_ids,train_y) for name,kernel in kernels.items()}
    np.savez_compressed(output / "text_lut.npz", **luts)
    metrics = {}
    predictions = {}
    control_predictions = {}
    for split in ("cal", "test", "shift"):
        batch = batches[split]
        end = batch["future"][:,-1]
        metrics[split] = {}
        for method, lut in luts.items():
            y_hat = predict(batch["telemetry"], lut).astype(np.float32)
            err = y_hat-end
            metrics[split][method] = dict(mean_distance=float(np.linalg.norm(err,axis=1).mean()),
                                       rmse_all=float(np.sqrt(np.mean(err**2))),
                                       rmse_axis=np.sqrt(np.mean(err**2,axis=0)).tolist())
            if method == name:
                predictions[split] = y_hat
            else:
                control_predictions[f"{split}_{method}"] = y_hat
    np.savez_compressed(output / "text_predictions.npz", **predictions)
    np.savez_compressed(output / "text_control_predictions.npz", **control_predictions)
    (output / "text_metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps(metrics,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "fit", "all"])
    parser.add_argument("--name", choices=list(CHECKPOINTS), default="qwen")
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--model")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--port", type=int, default=18043)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    cli = parser.parse_args()
    if cli.stage in ("extract", "all"):
        if not cli.model:
            parser.error("--model must point to the pinned Q4_K_M checkpoint")
        extract(cli)
    if cli.stage in ("fit", "all"):
        fit(cli.output, cli.name)
