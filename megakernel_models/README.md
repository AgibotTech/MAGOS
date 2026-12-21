# Models and published assets

## Target matrix

MAGOS includes 17 targets across 9 models. Each target fixes the model, GPU, and batch size. MAGOS uses one plan for all four context lengths (16, 128, 1,024, and 8,192 tokens). Select a model for its results and reproduction commands, or open the asset for its configuration, task graph, schedule, and measurements.

| GPU | Model | Batch | Experiment | Asset | Measurements |
|---|---|---:|---|---|---|
| RTX 4090D | [Qwen3-0.6B](qwen3_06b/hardware/rtx4090d/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_06b/hardware/rtx4090d/batch8/) | [Results](qwen3_06b/hardware/rtx4090d/batch8/results.json) |
| RTX 4090D | [Qwen3-1.7B](qwen3_17b/hardware/rtx4090d/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_17b/hardware/rtx4090d/batch8/) | [Results](qwen3_17b/hardware/rtx4090d/batch8/results.json) |
| RTX 4090D | [Qwen3-4B](qwen3_4b/hardware/rtx4090d/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_4b/hardware/rtx4090d/batch8/) | [Results](qwen3_4b/hardware/rtx4090d/batch8/results.json) |
| RTX 4090D | [Llama 3.2 1B Instruct](llama32_1b/hardware/rtx4090d/README.md#batch-8) | 8 | Engine comparison | [Files](llama32_1b/hardware/rtx4090d/batch8/) | [Results](llama32_1b/hardware/rtx4090d/batch8/results.json) |
| RTX 4090D | [Llama 3.2 3B](llama32_3b/hardware/rtx4090d/README.md#batch-8) | 8 | Engine comparison | [Files](llama32_3b/hardware/rtx4090d/batch8/) | [Results](llama32_3b/hardware/rtx4090d/batch8/results.json) |
| RTX 5090 | [Qwen3-0.6B](qwen3_06b/hardware/rtx5090/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_06b/hardware/rtx5090/batch8/) | [Results](qwen3_06b/hardware/rtx5090/batch8/results.json) |
| RTX 5090 | [Qwen3-4B](qwen3_4b/hardware/rtx5090/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_4b/hardware/rtx5090/batch8/) | [Results](qwen3_4b/hardware/rtx5090/batch8/results.json) |
| RTX 5090 | [Qwen3-8B](qwen3_8b/hardware/rtx5090/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_8b/hardware/rtx5090/batch8/) | [Results](qwen3_8b/hardware/rtx5090/batch8/results.json) |
| RTX 5090 | [Llama 3.2 1B Instruct](llama32_1b/hardware/rtx5090/README.md#batch-8) | 8 | Engine comparison | [Files](llama32_1b/hardware/rtx5090/batch8/) | [Results](llama32_1b/hardware/rtx5090/batch8/results.json) |
| RTX 5090 | [Llama 3.1 8B](llama31_8b/hardware/rtx5090/README.md#batch-8) | 8 | Engine comparison | [Files](llama31_8b/hardware/rtx5090/batch8/) | [Results](llama31_8b/hardware/rtx5090/batch8/results.json) |
| RTX 5090 | [Qwen3.5-4B](qwen3_5_4b/hardware/rtx5090/README.md#batch-1) | 1 | GOS ablation | [Files](qwen3_5_4b/hardware/rtx5090/batch1/) | [Results](qwen3_5_4b/hardware/rtx5090/batch1/results.json) |
| H100 SXM | [Llama 3.2 1B Instruct](llama32_1b/hardware/h100/README.md#batch-1) | 1 | Hazy comparison | [Files](llama32_1b/hardware/h100/batch1/) | [Results](llama32_1b/hardware/h100/batch1/results.json) |
| H100 SXM | [Qwen3.8-27B](qwen3_8_27b/hardware/h100/README.md#batch-1) | 1 | Engine comparison | [Files](qwen3_8_27b/hardware/h100/batch1/) | [Results](qwen3_8_27b/hardware/h100/batch1/results.json) |
| H100 SXM | [Qwen3.8-27B](qwen3_8_27b/hardware/h100/README.md#batch-2) | 2 | Engine comparison | [Files](qwen3_8_27b/hardware/h100/batch2/) | [Results](qwen3_8_27b/hardware/h100/batch2/results.json) |
| H100 SXM | [Qwen3.8-27B](qwen3_8_27b/hardware/h100/README.md#batch-4) | 4 | Engine comparison | [Files](qwen3_8_27b/hardware/h100/batch4/) | [Results](qwen3_8_27b/hardware/h100/batch4/results.json) |
| H100 SXM | [Qwen3.8-27B](qwen3_8_27b/hardware/h100/README.md#batch-8) | 8 | Engine comparison | [Files](qwen3_8_27b/hardware/h100/batch8/) | [Results](qwen3_8_27b/hardware/h100/batch8/results.json) |
| H100 SXM | [Qwen3.8-27B](qwen3_8_27b/hardware/h100/README.md#batch-16) | 16 | Engine comparison | [Files](qwen3_8_27b/hardware/h100/batch16/) | [Results](qwen3_8_27b/hardware/h100/batch16/results.json) |

The [main comparison](../README.md#benchmarks) covers 15 targets with MAGOS, vLLM, SGLang, and MPK. The other two targets cover the [seven GOS variants](qwen3_5_4b/hardware/rtx5090/batch1/ablation/README.md) and the [Hazy comparison](llama32_1b/hardware/h100/README.md).

## Running a published target

Follow the [Quickstart](../README.md#quickstart) to install the CLI. The alias `qwen3_06b` selects the checkpoint and revision in [model.yaml](qwen3_06b/model.yaml). For gated models, obtain access on Hugging Face and run `hf auth login` or set `HF_TOKEN`.

```bash
magos download qwen3_06b
asset=megakernel_models/qwen3_06b/hardware/rtx5090/batch8
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel --print-command
magos benchmark "$asset" megakernel
```

Each asset’s `run.sh` delegates to `magos benchmark`. Results go to `build/runs/<hardware>/<model>/batch<N>/<engine>/<timestamp>/`. Use `--output` for a new output directory, `MAGOS_BUILD_DIR` for a different build root, or `MAGOS_PYTHON` to select an interpreter. The [environment manifest](../envs/reproduction.toml) records the dependencies for each GPU and engine.

## Replaying fixed single-step inputs

After downloading the checkpoint above, run the following example on an RTX 5090.

```python
from megakernel_models import Asset, Engine

target = Asset("megakernel_models/qwen3_06b/hardware/rtx5090/batch8")
case = target.inputs(128)
with Engine.from_pretrained("qwen3_06b", asset=target) as engine:
    engine.prefill(case["prompts"])
    logits = engine.decode(case["tokens"]).clone()
```

The prompts at 16, 128, and 1,024 tokens are prefixes of the 8,192-token prompts. The benchmark feeds fixed decode tokens, which can differ from the model’s predictions. Copy logits before retaining them across steps because the backend reuses its buffers.

## Published asset layout

Each target lives under `megakernel_models/<model>/hardware/<hardware>/batch<N>/`. Its parent hardware directory contains the results and reproduction guide. The model’s `model.yaml` records the checkpoint, revision, target list, and either model dimensions or a reference to the source configuration.

| Path | Contents |
|---|---|
| `config.yaml` | Runtime settings, contexts, and numerical checks |
| `engine.py`, `ops/` | Decode backend and GPU operators |
| `dag.json.xz`, `plan.json` | Compressed task graph and fixed worker queues |
| `baselines/inputs.json`, `baselines/hf_reference.pt.gz` | Fixed inputs and shared Hugging Face reference logits |
| `results.json` | MAGOS timings and numerical checks |
| `baselines/<engine>.json` | Comparison results where available |
| `run.sh` | Benchmark entry point |

Each MAGOS result records `gpu_decode_us` in microseconds and `mbu` as a fraction. The tables report milliseconds and percentages. Check `numerics` and `numerical_pass` for each context. Qwen3.8-27B also reports a separate `quality_diagnostic` for MAGOS. See the [comparison protocol](baselines/README.md) for the measurement scope and baseline settings.

## Hugging Face interface

[Engine](engine.py) supports compatible causal LMs and the text components of supported multimodal models with `text_config`. Use an alias, a cached Hugging Face Hub ID, or a local checkpoint directory. Set `MAGOS_MODEL_DIR` to resolve aliases under a local model root. The [model specification](spec.py) and [asset configuration](config.py) define the dimensions each backend accepts.

Use `Engine(model, tokenizer)` for an existing Transformers model. The [Python example](../README.md#python-api) shows how to switch backends. `generate()` pads a short batch or splits large requests into batches of the target size. Switching backends resets active requests.

[Buffers](buffers.py) manage shared KV storage. The [runtime](runtime.py) binds weights, encodes worker queues, and launches kernels. The [benchmark launcher](baselines/launch.toml) selects the runner for each engine.

## Figures

Run from the repository root with the `plot` extra installed.

```bash
python -m paper.plot_mbu
python -m paper.plot_mbu ablation
```
