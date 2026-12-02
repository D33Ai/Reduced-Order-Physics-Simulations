# External language checkpoints

Three frozen instruction-tuned, autoregressive transformers encode the same scalar text. The probe treats the two physical axes independently, a structural prior supplied to the reader. For a recorded trajectory, each axis has three integers in [0,8]. We lexicographically enumerate all 729 possible scalar histories. The exact text, including spaces and punctuation, is `Track: {a},{b},{c}.`. No simulator positions, targets, rationales, or test labels enter this encoding. A recurrent world model in the separate neural suite receives the same telemetry through a numeric interface.

| Checkpoint | Weights | Probe width |
|---|---|---:|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | [Official Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | 1536 |
| [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | [Community Q4_K_M](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/1f03464768bfcc0319fc50da8ff5fb20b6417ba2) | 2048 |
| [OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | [Official Q4_K_M](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/tree/62f8c199538474c3e33ed5d7e0580abd66686a27) | 2048 |

The encoder feature is the L2-normalized last-token hidden vector from llama.cpp. Each of the two supervised heads fits a linear kernel ridge regression with penalty 0.1 fixed throughout. The intercept is that axis's training-target mean, and predictions are clipped to the playing area. To reproduce the objective efficiently, we collapse identical triplets by their counts and mean labels. Kernels have unit diagonal throughout. The main readouts fit 8,192 labeled training episodes. The five-model cross-check refits each language readout using the same 256 examples used for the video readouts, then uses 96 new episodes for fusion and 128 per held-out condition.

We include three matched probe controls: a positional one-hot kernel, the exact identity kernel over triplets, and the pretrained Gram matrix with both axes permuted identically relative to triplet identities (same fixed permutation). With only 729 possible inputs, many test triplets recur across episodes. Thus this experiment can measure predictive reuse and distinguish structure from memorization in specific controls, while further domain transfer requires a new task.

The direct-answer arm supplies the public reflection rule in the prompt and greedily generates one digit under a 0–8 grammar, with no training or demonstrations. Each distinct axis history observed in the first 128 canonical episodes from calibration, IID, and shift is prompted once. This **conditional digit decision** and a trained hidden-state readout answer different questions. Each JSON receipt contains the exact prompt and raw outcomes by input. Model-majority voting or averaging language features alone does not provide independent evidence when all three see exactly the same sensor.

## Reproduce

NumPy and SciPy suffice to rerun the probes with saved hidden states. The lower-level extraction additionally requires [llama.cpp build b12931](https://github.com/ggml-org/llama.cpp/releases/tag/b12931), the pinned model GGUF, and its tokenizer metadata (contained in the GGUF). No model weights are redistributed. Per-checkpoint SHA-256s, expected tensor widths, and revisions are enforced by `text_probe.py`.

```sh
python text_probe.py fit --name qwen --output outputs
python text_probe.py fit --name smol --output outputs/smol
python text_probe.py fit --name olmo --output outputs/olmo
python extensions/five_model_panel.py
```

Use `all` instead of `fit` to regenerate features. Supply `--server /path/to/llama-server --model /path/to/file.gguf`. The inference server runs on loopback and the script terminates it after extraction. For direct model answers, run `python text_zeroshot.py --name qwen --model /path/to/file.gguf --server /path/to/llama-server`. Substitute the desired model alias and checkpoint for each run. The code supports CPU inference and records the backend build. Matrix libraries, hardware, and quantized backends can produce small numeric differences.

To repeat the exploratory representational comparison, run `python extensions/text_geometry.py`. It computes linear centered kernel alignment on the complete 729-input alphabet. Its two permutation controls test whole-row identity and arbitrary digit recoding at each position. Exact position-equality survives the latter. The prompt is shared and the 729 histories are weighted uniformly, including histories rare in simulator episodes.

To compare direct decisions by all three models on identical rows and add persistence and center baselines, run `python extensions/direct_answers.py` after regenerating the three zero-shot receipts. Fitted probes use 8,192 training rows and receive their own columns. Calibration-only axis weights are optional for the direct-answer collective.
