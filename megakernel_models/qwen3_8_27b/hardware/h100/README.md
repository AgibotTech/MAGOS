# Qwen3.8-27B · H100 SXM

MAGOS achieves **78.51%–88.68% logical MBU** across 20 points on one H100 SXM (80 GB) with BF16 weights and KV cache.

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**. Follow the engine links for timings and numerical checks.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. We tested FlashAttention 3, FlashInfer, and Triton with different `torch.compile` settings and selected the lowest geometric mean latency for each engine and batch size.

† Failed the numerical check against the Hugging Face reference. All timings are included.

‡ MAGOS passed the finite-logit check. Cosine similarity fell below 0.999 in the [separate quality check](quality.py) despite matching top-1.

## Batch 1

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch1/results.json) | In-kernel | — | 17.254 / 88.60% | 17.240 / 88.68% | 17.262 / 88.67% | 17.538 / 88.07% |
| [vLLM](batch1/baselines/vllm.json) | FlashAttention 3 | on | 18.753 / 81.51% | 18.775 / 81.43% † | 18.745 / 81.66% † | 18.530 / 83.36% † |
| [SGLang](batch1/baselines/sglang.json) | FlashAttention 3 | on | 18.798 / 81.32% | 18.816 / 81.25% | 18.872 / 81.11% | 18.721 / 82.51% |
| [MPK](batch1/baselines/mpk.json) | Paged (SM90) | — | 22.880 / 66.81% | 23.132 / 66.09% | 24.409 / 62.71% † | 34.734 / 44.47% † |

[Configuration](batch1/config.yaml) · [Task graph](batch1/dag.json.xz) · [Schedule](batch1/plan.json) · [Fixed inputs](batch1/baselines/inputs.json) · [Reference logits](batch1/baselines/hf_reference.pt.gz)

## Batch 2

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch2/results.json) | In-kernel | — | 17.983 / 85.01% | 17.983 / 85.03% | 18.094 / 84.70% | 18.581 / 83.99% |
| [vLLM](batch2/baselines/vllm.json) | FlashAttention 3 | on | 19.469 / 78.52% | 19.500 / 78.42% † | 19.571 / 78.31% † | 19.896 / 78.44% † |
| [SGLang](batch2/baselines/sglang.json) | FlashAttention 3 | off | 19.206 / 79.60% | 19.286 / 79.29% † | 19.347 / 79.22% † | 19.678 / 79.31% † |
| [MPK](batch2/baselines/mpk.json) | Paged (SM90) | — | 23.202 / 65.89% | 23.205 / 65.90% | 24.604 / 62.29% † | 35.007 / 44.58% † |

[Configuration](batch2/config.yaml) · [Task graph](batch2/dag.json.xz) · [Schedule](batch2/plan.json) · [Fixed inputs](batch2/baselines/inputs.json) · [Reference logits](batch2/baselines/hf_reference.pt.gz)

## Batch 4

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch4/results.json) | In-kernel | — | 17.889 / 85.46% | 17.886 / 85.52% | 18.017 / 85.29% ‡ | 18.693 / 85.20% |
| [vLLM](batch4/baselines/vllm.json) | FlashAttention 3 | on | 19.631 / 77.87% | 19.355 / 79.03% † | 19.416 / 79.14% † | 20.046 / 79.45% † |
| [SGLang](batch4/baselines/sglang.json) | FlashAttention 3 | off | 19.594 / 78.02% | 19.589 / 78.08% † | 19.667 / 78.13% † | 20.304 / 78.44% † |
| [MPK](batch4/baselines/mpk.json) | Paged (SM90) | — | 23.853 / 64.09% | 24.068 / 63.56% | 25.473 / 60.32% † | 36.779 / 43.30% † |

[Configuration](batch4/config.yaml) · [Task graph](batch4/dag.json.xz) · [Schedule](batch4/plan.json) · [Fixed inputs](batch4/baselines/inputs.json) · [Reference logits](batch4/baselines/hf_reference.pt.gz)

## Batch 8

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 18.495 / 82.67% | 18.511 / 82.69% | 18.694 / 82.63% ‡ | 20.050 / 82.63% |
| [vLLM](batch8/baselines/vllm.json) | FlashAttention 3 | on | 19.751 / 77.41% | 19.778 / 77.39% † | 19.930 / 77.50% † | 21.154 / 78.32% † |
| [SGLang](batch8/baselines/sglang.json) | FlashAttention 3 | off | 20.312 / 75.27% | 20.322 / 75.32% † | 20.501 / 75.34% † | 21.732 / 76.24% † |
| [MPK](batch8/baselines/mpk.json) | Paged (SM90) | — | 24.914 / 61.37% | 24.985 / 61.26% † | 26.539 / 58.20% † | 38.992 / 42.49% † |

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Batch 16

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch16/results.json) | In-kernel | — | 19.478 / 78.51% | 19.493 / 78.62% ‡ | 19.833 / 78.69% ‡ | 22.170 / 80.51% |
| [vLLM](batch16/baselines/vllm.json) | FlashAttention 3 | on | 20.599 / 74.23% | 20.630 / 74.29% † | 20.991 / 74.35% † | 23.406 / 76.26% † |
| [SGLang](batch16/baselines/sglang.json) | FlashInfer | on | 20.929 / 73.06% | 20.987 / 73.03% † | 21.308 / 73.24% † | 23.661 / 75.44% † |
| [MPK](batch16/baselines/mpk.json) | Paged (SM90) | — | 27.360 / 55.89% | 27.434 / 55.87% † | 28.957 / 53.90% † | 40.840 / 43.70% † |

[Configuration](batch16/config.yaml) · [Task graph](batch16/dag.json.xz) · [Schedule](batch16/plan.json) · [Fixed inputs](batch16/baselines/inputs.json) · [Reference logits](batch16/baselines/hf_reference.pt.gz)

Across all five batches and four context lengths, MAGOS achieves a **7.00%** geometric mean throughput gain over the faster of vLLM and SGLang at each point and a **1.488×** geometric mean speedup over [MPK](#mirage-persistent-kernel-mpk).

![Single-step decode MBU on H100 SXM](../../../../paper/figures/qwen3_8_27b_h100_batch_mbu.png)

## Reproduction

Run from the repository root. With the [CPU dependencies](../../../../README.md#cpu-only-checks) installed, these commands rebuild all five schedules and compare them byte for byte with the published plans.

```bash
for n in 1 2 4 8 16; do
  asset=megakernel_models/qwen3_8_27b/hardware/h100/batch$n
  magos schedule --asset "$asset" --rebuild "build/batch$n-plan.json"
  cmp "$asset/plan.json" "build/batch$n-plan.json"
done
```

To regenerate the chart from the published JSON files, run `python -m paper.plot_mbu h100`.

For GPU benchmarks, use one H100 SXM (80 GB) and Python 3.12. The NVIDIA PyTorch 25.06 container supplies the CUDA 12.9 and PyTorch 2.8.0a0 stack used for MAGOS.

```bash
docker run --rm -it --gpus all --ipc=host -v "$PWD:/workspace/magos" \
  -w /workspace/magos nvcr.io/nvidia/pytorch:25.06-py3 bash
```

Inside the container or equivalent environment, install the CLI and create the [engine environments](../../../../envs/reproduction.toml). To reuse a local checkpoint, set `$MAGOS_MODEL_DIR` or pass `--model <path>` and skip the download.

```bash
python3.12 -m pip install -e . uv==0.11.16
bash envs/setup.sh h100 megakernel
bash envs/setup.sh h100 vllm
bash envs/setup.sh h100 sglang
magos download qwen3_8_27b

asset=megakernel_models/qwen3_8_27b/hardware/h100
for batch in 1 2 4 8 16; do
  for engine in megakernel vllm sglang; do
    CUDA_VISIBLE_DEVICES=0 magos benchmark "$asset/batch$batch" "$engine"
  done
done
```

Each run writes to a fresh directory under `build/runs/h100/qwen3_8_27b/batch<N>/<engine>/`. To inspect the exact launch arguments, run `magos benchmark "$asset/batch16" vllm --print-command`. The [compile compatibility shim](../../../baselines/h100/compat.py) works on temporary copies and leaves installed packages unchanged.

## Implementation

- Qwen3.8-27B has 16 full-attention layers and 48 Gated DeltaNet layers. The table lists the full-attention backend. All engines use `TP=1`.
- [vLLM](../../../baselines/h100/vllm.py) `0.32.0+cu129` captures a graph that includes the LM head. [SGLang](../../../baselines/h100/sglang.py) `0.5.18` replays its native full-logits graph. Compiled SGLang runs use `max-autotune-no-cudagraphs` with separate graph capture. Each engine runs two rounds of three warmups and nine timed steps and reports the median of the two round medians.
- CUDA events exclude state restoration. [Logical MBU](../../../metrics.py) uses 51,243,909,120 bytes of weights plus 65,536 bytes per history token and 10,240 bytes per input embedding per request, divided by elapsed time and 3,352.3 GB/s. The numerator excludes fixed-size recurrent state.
- At batch 16, MAGOS reduces latency relative to vLLM by 5.44%, 5.51%, 5.52%, and 5.28% in order of increasing context length. A second H100 measured 19.501, 19.522, 19.862, and 22.192 ms. [Samples, errors, and counters](batch16/results.json)
- The [batch 16 configuration](batch16/config.yaml) uses ten 16,640-byte shared pages per CTA. The [schedule](batch16/plan.json) places 128 attention tasks starting at worker 92 and reuses 132 queues across all four context lengths.

### Mirage Persistent Kernel (MPK)

MPK uses the [Qwen3.5 branch](https://github.com/mirage-project/mirage/pull/746) at `345e41322610ae6cf46801b379adcef9270e288c` with the [Hopper patch and adapter](baselines/mpk). Each batch reuses one 64-layer graph across all four contexts in `online_notoken` mode with 128 workers and 16 schedulers.

All 124 full-vocabulary logit rows were finite. Logits and mutable states replayed bit for bit at all 20 points, but 12 points failed the Hugging Face reference check. Maximum absolute error was 8.9531 and maximum RMSE was 1.624217. [Batch 1](batch1/baselines/mpk.json) · [Batch 2](batch2/baselines/mpk.json) · [Batch 4](batch4/baselines/mpk.json) · [Batch 8](batch8/baselines/mpk.json) · [Batch 16](batch16/baselines/mpk.json)

Use the same container and checkpoint as above, with Rust and Cargo installed. The [build script](../../../../envs/h100/mpk/build.sh) builds the pinned wheel in `build/mpk/` and installs it in `envs/h100/mpk/.venv/`.

```bash
bash envs/setup.sh h100 mpk
asset=megakernel_models/qwen3_8_27b/hardware/h100
for batch in 1 2 4 8 16; do
  CUDA_VISIBLE_DEVICES=0 magos benchmark "$asset/batch$batch" mpk
done
```

The [MPK runner](baselines/mpk/benchmark.py) restores KV, convolution, and FP32 recurrent state before each timed step. CUDA events span queue preparation, embedding lookup, all 64 layers, and the LM head across worker and scheduler streams. Each point uses two rounds of three warmups and nine samples.

<details>
<summary>Additional MPK checks for limited GPU memory</summary>

Run graph compilation, a two-layer check (layers 0 and 3), or a streamed 64-layer check that loads four layers at a time. The [streamed check](batch1/baselines/mpk.json) evaluates numerical agreement at batch 1 and 16 tokens. These checks are separate from the full-model timings.

```bash
py=envs/h100/mpk/.venv/bin/python
module=megakernel_models.qwen3_8_27b.hardware.h100.baselines.mpk
CUDA_VISIBLE_DEVICES=0 "$py" -m "$module.compile_graph" --batch 16 --output build/mpk-compile-b16
CUDA_VISIBLE_DEVICES=0 "$py" -m "$module.check_layers" --batch 16 --context 16 --output build/mpk-layers-b16
CUDA_VISIBLE_DEVICES=0 "$py" -m "$module.check_streamed" --batch 1 --context 16 --output build/mpk-streamed-b1
```

</details>
