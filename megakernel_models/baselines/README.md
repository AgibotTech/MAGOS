# Single-step decode baselines

## Configuration selection

We tuned vLLM and SGLang independently for each model, GPU, and batch size. We varied the attention backend, `torch.compile` setting, and CUDA Graph setting. We selected the lowest geometric mean GPU decode latency across 16, 128, 1,024, and 8,192 tokens. Every selected configuration uses full CUDA Graph replay. The [target matrix](../README.md#target-matrix) links to the selected settings and raw measurements.

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. For each GPU, we compute two geometric means over 20 points. The first uses the faster of vLLM and SGLang at each point. The second uses MPK. Both divide baseline latency by MAGOS latency.

The comparisons include every timing. Each results table marks failed numerical checks (†) and separate MAGOS quality diagnostics (‡). The checks vary by runner. See the [RTX checks](__init__.py), [H100 baseline checks](h100/common.py), and [Qwen3.8-27B diagnostics](../qwen3_8_27b/hardware/h100/quality.py).

### RTX 4090D

[Selected configurations](../../README.md#rtx-4090d) · [vLLM runner](rtx4090d/vllm.py) · [SGLang runner](rtx4090d/sglang.py) · [Search script](rtx4090d/search.py) · [Measurement protocol](../../envs/rtx4090d/README.md#configuration-selection-and-measurement-protocol)

### RTX 5090

[Selected configurations](../../README.md#rtx-5090) · [vLLM runner](rtx5090/vllm.py) · [SGLang runner](rtx5090/sglang.py) · [Measurement protocol](rtx5090/common.py)

### H100 SXM

[Selected configurations](../../README.md#h100-sxm) · [vLLM runner](h100/vllm.py) · [SGLang runner](h100/sglang.py) · [Measurement protocol](../qwen3_8_27b/hardware/h100/README.md#implementation)

## Mirage Persistent Kernel (MPK)

RTX 4090D and RTX 5090 share the [batch 8 MPK runner](mpk.py). Fixed inputs, shared HF reference logits, and MPK measurements are committed in each asset's `batch8/baselines/{inputs.json,hf_reference.pt.gz,mpk.json}`. Each model's hardware README reports MAGOS, vLLM, SGLang, and MPK side by side.

## RTX 4090D Single-Step Decode MBU

Each cell shows **MAGOS / MPK** logical MBU at a nominal bandwidth of 1.0081 TB/s.

| Model | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B](../qwen3_06b/hardware/rtx4090d/README.md#batch-8) | 77.21% / 53.55% † | 75.15% / 54.91% | 81.39% / 65.65% | 90.89% / 85.14% † |
| [Qwen3-1.7B](../qwen3_17b/hardware/rtx4090d/README.md#batch-8) | 83.52% / 73.22% | 84.03% / 73.39% | 85.71% / 76.54% | 90.67% / 86.55% |
| [Qwen3-4B](../qwen3_4b/hardware/rtx4090d/README.md#batch-8) | 89.80% / 79.62% | 89.07% / 79.61% | 89.30% / 80.98% | 91.87% / 87.06% |
| [Llama 3.2 1B Instruct](../llama32_1b/hardware/rtx4090d/README.md#batch-8) | 89.02% / 74.81% | 89.61% / 74.81% | 90.62% / 76.18% | 92.39% / 82.82% |
| [Llama 3.2 3B](../llama32_3b/hardware/rtx4090d/README.md#batch-8) | 89.57% / 81.38% | 89.66% / 81.36% † | 90.19% / 82.67% | 92.31% / 87.93% |

† The MPK logits failed the recorded numerical check against the Hugging Face reference. The timing is included in the comparison.

All 20 points produce finite full-vocabulary logits, bit-exact eager vs. CUDA Graph replay, and bit-exact historical KV preservation across all 8 requests.

For all three failing points, reversing the 8-request order in a separate process and restoring row order reproduced identical logits elementwise.

RTX 4090D uses upstream MPK's 96 worker CTAs and 72 scheduler warps, reusing one graph across all four contexts. Timing follows the RTX 4090D baseline protocol: 10 warmup replays, 5 rounds × 31 CUDA-event samples, reporting the median of the 5 round medians. An early Qwen3-1.7B 8,192-token stall was resolved in the final shared implementation (verified at 12.566 ms with bit-exact reversed-order replay). [Environment and reproduction](../../envs/rtx4090d/README.md#mpk-reproduction)

## RTX 5090 Single-Step Decode MBU

Each cell shows **MAGOS / MPK** logical MBU at a nominal bandwidth of 1.792 TB/s.

| Model | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| [Qwen3-0.6B](../qwen3_06b/hardware/rtx5090/README.md#batch-8) | 76.54% / 44.87% | 74.71% / 45.63% | 80.60% / 56.10% | 89.11% / 78.48% † |
| [Qwen3-4B](../qwen3_4b/hardware/rtx5090/README.md#batch-8) | 87.69% / 75.44% | 87.77% / 75.21% | 88.19% / 76.62% | 90.76% / 83.21% |
| [Qwen3-8B](../qwen3_8b/hardware/rtx5090/README.md#batch-8) | 91.31% / 83.42% | 91.56% / 83.20% | 91.71% / 83.50% | 92.70% / 85.92% |
| [Llama 3.2 1B Instruct](../llama32_1b/hardware/rtx5090/README.md#batch-8) | 87.35% / 70.17% | 87.87% / 69.14% | 86.58% / 70.54% | 88.82% / 77.65% |
| [Llama 3.1 8B](../llama31_8b/hardware/rtx5090/README.md#batch-8) | 92.96% / 83.96% † | 92.91% / 83.35% | 92.66% / 83.75% | 93.20% / 86.38% |

† The MPK logits failed the recorded numerical check against the Hugging Face reference. The timing is included in the comparison.

All 20 points produce finite logits and bit-exact eager vs. CUDA Graph replay; both failing points also matched bit-for-bit under reversed request ordering.

## RTX 5090 Reproduction

Run from the repository root using the RTX 5090 MPK environment (NGC PyTorch 25.06, Python 3.12, CUDA 12.9). `envs/setup.sh` builds a wheel from pinned `third_party/mpk` into `envs/rtx5090/mpk/.venv/`, placing build intermediates and caches under `build/`.

```bash
envs/setup.sh rtx5090 mpk

for model in qwen3_06b qwen3_4b qwen3_8b llama32_1b llama31_8b; do
    asset="megakernel_models/$model/hardware/rtx5090/batch8"
    magos benchmark "$asset" mpk
done
```

Use `--contexts 16 8192` to measure specific contexts, `--model <path-or-repo>` to point at checkpoints, and `--output DIR` to override the default `build/runs/rtx5090/<model>/batch8/mpk/<timestamp>/` directory. Outputs record every timing sample, per-request logit errors, and `numerical_pass`; on numerical failure the runner saves measurements before exiting non-zero.

## RTX 5090 Adaptation and Measurement Details

- Pinned to Mirage commit `63af900000d8928a885f7af7889a3448621e18a9` using the SM120 PTX path, 160 worker CTAs, 40 scheduler warps, and 256-token KV pages. One compiled graph is reused across all four contexts, decoding one token per request across batch 8.
- Projection tiles bind dense BF16 checkpoint rows directly via MPK `fuse_tensors`. Qwen3 enables Q/K head RMSNorm; Llama disables Q/K head RMSNorm and uses its checkpoint RoPE parameters. RMSNorm epsilon is passed per model while preserving reference BF16 rounding. Paged attention indexes per-request page tables and sizes CTA shared memory to per-request capacity.
- Historical KV pages are populated via each asset's HF prefill. CUDA events time the CUDA Graph spanning native embedding, all transformer layers, and full-vocabulary LM head (synchronizing worker and scheduler streams), excluding prefill, CPU scheduling, and sampling. Protocol: 5 warmup replays, 3 rounds × 31 samples, reporting the median of the 3 round medians.
- Full-vocabulary logits for each request are compared against `baselines/hf_reference.pt.gz` under `config.yaml` thresholds, alongside bit-exact eager vs. graph replay checks.
- Logical MBU = `(projection + LM head weights + 8 × historical KV + 8 × input embedding rows) / (GPU decode latency × 1.792 TB/s)`, computed via `megakernel_models.metrics` and each asset's `accounting` section. End-to-end TTFT and TPOT fields are left null.
