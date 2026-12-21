# RTX 4090D · Batch 8 Single-Step Decode Comparison

Covers Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Llama 3.2 1B Instruct, and Llama 3.2 3B. Each model selects one vLLM configuration and one SGLang configuration reused across 16, 128, 1,024, and 8,192 tokens. Eight requests use distinct prefixes and fixed decode tokens at the target positions.

## Environment and Reproduction

Historical measurements ran on a single RTX 4090D (24 GiB, SM 8.9, 114 SMs, driver 580.178.04). The archived vLLM and SGLang baselines used CPython 3.12.13, PyTorch 2.13.0+cu130, vLLM 0.32.0, and SGLang 0.5.18 in separate environments (exact pins in `envs/reproduction.toml`). When system `nvcc` is unavailable or incompatible, `envs/setup.sh` can provision CUDA 13.0 headers/tools under `build/toolchains/rtx4090d/cu130/` for FlashInfer JIT (pass `--skip-toolchain` on hosts with an existing CUDA toolkit, e.g., CUDA 12.x drivers).

On standard RTX 4090 GPUs (128 SMs, SM 8.9), MAGOS runs these 114-SM targets automatically via capability-based device matching (`actual_sm >= 114`). On hosts with CUDA 12.x drivers older than 580 (e.g., Driver 550), vLLM 0.32.0 and SGLang 0.5.18 run natively using the `cu129` wheels (`torch==2.13.0+cu129`, `vllm==0.32.0+cu129`, `sglang-kernel==0.4.6.post1+cu129`) instead of `cu130`.

```bash
envs/setup.sh rtx4090d vllm
envs/setup.sh rtx4090d sglang
asset=megakernel_models/qwen3_06b/hardware/rtx4090d/batch8
magos download qwen3_06b
magos benchmark "$asset" vllm --print-command
magos benchmark "$asset" vllm
magos benchmark "$asset" sglang
```

Checkpoints are resolved from `$HF_HOME`, `$MAGOS_MODEL_DIR`, or an explicit `--model <path-or-hf-repo-id>`. The runner reads parameters, fixed inputs, and HF reference logits from the asset directory and writes outputs under `build/runs/rtx4090d/` (or `MAGOS_BUILD_DIR`). Pass `--contexts`, `--backend`, `--model`, or `--output` to customize a run. Each reproduction saves per-sample CUDA event timings and output logits.

## Configuration Selection and Measurement Protocol

Attention backends are first evaluated with compilation and CUDA Graphs enabled: FlashInfer, FlashAttention, and Triton Attention for vLLM; FlashInfer and Triton for SGLang. On FlashInfer, all four combinations of compilation and CUDA Graph on/off are compared (in SGLang 0.5.18, decode compilation occurs during graph capture). vLLM uses MRv2 with compile mode 3 and Inductor GEMM autotuning. Both engines run TP1, BF16 weights, and BF16 KV cache, enabling QK-norm/RoPE fusion on Qwen models. KV caches are populated from real prefixes (2,048-token prefill budget for vLLM; per-request prefill merged into 8 KV mappings for SGLang).

Candidates must produce finite full-vocabulary logits and match bit-for-bit across fixed-position replays. Selection minimizes the unweighted geometric mean of single-step latency across all four contexts. Selected configurations are then re-measured in fresh standalone processes with profiling disabled across 5 rounds × 31 CUDA-event samples per context, reporting the median of the 5 round medians. To sweep all candidates for one model serially on a single GPU:

```bash
python3 -m megakernel_models.baselines.rtx4090d.search "$asset" vllm build/search-4090d-q06-vllm
python3 -m megakernel_models.baselines.rtx4090d.search "$asset" sglang build/search-4090d-q06-sglang
```

Timing spans from prepared inputs and KV metadata through full-vocabulary logits, excluding compilation, graph capture, prefill, request scheduling, and sampling. SGLang replays its native full graph. Because vLLM's native FULL graph outputs hidden states, the measured graph recaptures the same model forward, persistent hidden copy, gather, and native LM head using the captured metadata and live buffers, then verifies elementwise equality against engine decode logits. Eager runs invoke the model directly at the same position (including host kernel launch gaps). End-to-end TTFT/TPOT fields are left null.

Logical MBU divides useful bytes (projection + LM head weights, historical KV, and 8 input embedding rows) by single-step GPU latency and nominal bandwidth (1,008.1 GB/s).

## MAGOS Reproduction

Historical measurements used CUDA Toolkit 12.9, Python 3.10, PyTorch 2.9.1+cu128, CuTe DSL 4.8.0, and Transformers 4.52.4. Each model launches one persistent CTA per SM across 114 SMs (16 consumer warps, 4 management warps, 2 instruction slots). HF prefill populates BF16 KV caches per request, after which a CUDA Graph captures embedding gather, barrier reset, and the full-logits megakernel with tracing off.

```bash
envs/setup.sh rtx4090d megakernel
magos benchmark megakernel_models/qwen3_06b/hardware/rtx4090d/batch8 megakernel
```

## MPK Reproduction

MPK builds from pinned Mirage commit `63af9000` with CUDA Toolkit 12.9, Python 3.10, PyTorch 2.9.1+cu128, and Transformers 4.52.4 (requires `uv`, Rust/Cargo, CMake ≥ 3.24, C++ toolchain, and Python headers). The setup script compiles the SM89 extension under `build/mpk/` and installs the wheel into `envs/rtx4090d/mpk/.venv/`.

```bash
envs/setup.sh rtx4090d mpk
asset=megakernel_models/qwen3_06b/hardware/rtx4090d/batch8
magos benchmark "$asset" mpk
```

All five models share MPK's native PTX path, 64-row linear tiling, and default 114-SM partitioning (96 worker CTAs, 72 scheduler warps). Each model compiles one graph executed at 1 token per request per step. Both RTX 4090D and RTX 5090 share the batch-8 graph and page-table patches; RTX 4090D adds the SM89 patch to honor each checkpoint's RMSNorm epsilon. QK norm is enabled on Qwen3 and disabled on Llama, with RoPE tables built from the corresponding HF model. [Shared runner](../../megakernel_models/baselines/mpk.py) · [SM89 patch](mpk/sm89.patch)

Historical KV is populated via MAGOS's HF prefill. Each CUDA Graph replay covers MPK prepare, worker, and scheduler streams and waits for completion before outputting 8 rows of full-vocabulary logits. `baselines/mpk.json` stores 5 × 31 timings, logical bytes, per-request HF errors, and fixed-position replay checks.

## Single-Step GPU Decode Latency Across Four Engines

Each cell reports GPU decode latency in milliseconds. † marks logits that failed the recorded numerical check against the Hugging Face reference. All timings are included. Select a model for logical MBU, numerical checks, and reproduction commands.

| Model | Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|---|:---:|---:|---:|---:|---:|
| [Qwen3-0.6B](../../megakernel_models/qwen3_06b/hardware/rtx4090d/README.md) | MAGOS | In-kernel | — | 1.550 | 1.729 | 2.598 | 9.504 |
| [Qwen3-0.6B](../../megakernel_models/qwen3_06b/hardware/rtx4090d/README.md) | vLLM | Triton | on | 1.800 † | 1.912 | 2.793 | 10.044 † |
| [Qwen3-0.6B](../../megakernel_models/qwen3_06b/hardware/rtx4090d/README.md) | SGLang | FlashInfer | on | 1.806 † | 1.934 | 2.808 | 9.840 † |
| [Qwen3-0.6B](../../megakernel_models/qwen3_06b/hardware/rtx4090d/README.md) | MPK | Paged (SM89 PTX) | — | 2.235 † | 2.365 | 3.220 | 10.146 † |
| [Qwen3-1.7B](../../megakernel_models/qwen3_17b/hardware/rtx4090d/README.md) | MAGOS | In-kernel | — | 4.104 | 4.200 | 5.070 | 11.988 |
| [Qwen3-1.7B](../../megakernel_models/qwen3_17b/hardware/rtx4090d/README.md) | vLLM | Triton | on | 4.296 | 4.430 † | 5.308 † | 12.482 † |
| [Qwen3-1.7B](../../megakernel_models/qwen3_17b/hardware/rtx4090d/README.md) | SGLang | FlashInfer | on | 4.267 | 4.395 | 5.278 † | 12.243 † |
| [Qwen3-1.7B](../../megakernel_models/qwen3_17b/hardware/rtx4090d/README.md) | MPK | Paged (SM89 PTX) | — | 4.682 | 4.810 | 5.677 | 12.558 |
| [Qwen3-4B](../../megakernel_models/qwen3_4b/hardware/rtx4090d/README.md) | MAGOS | In-kernel | — | 8.907 | 9.127 | 10.278 | 19.120 |
| [Qwen3-4B](../../megakernel_models/qwen3_4b/hardware/rtx4090d/README.md) | vLLM | FlashInfer | on | 9.416 | 9.573 † | 10.710 † | 19.565 |
| [Qwen3-4B](../../megakernel_models/qwen3_4b/hardware/rtx4090d/README.md) | SGLang | FlashInfer | on | 9.630 | 9.791 † | 10.902 † | 19.767 † |
| [Qwen3-4B](../../megakernel_models/qwen3_4b/hardware/rtx4090d/README.md) | MPK | Paged (SM89 PTX) | — | 10.046 | 10.211 | 11.334 | 20.176 |
| [Llama 3.2 1B Instruct](../../megakernel_models/llama32_1b/hardware/rtx4090d/README.md) | MAGOS | In-kernel | — | 2.759 | 2.773 | 2.999 | 4.959 |
| [Llama 3.2 1B Instruct](../../megakernel_models/llama32_1b/hardware/rtx4090d/README.md) | vLLM | FlashInfer | on | 3.006 | 3.052 | 3.301 | 5.281 |
| [Llama 3.2 1B Instruct](../../megakernel_models/llama32_1b/hardware/rtx4090d/README.md) | SGLang | Triton | on | 2.950 | 3.011 | 3.250 | 5.233 |
| [Llama 3.2 1B Instruct](../../megakernel_models/llama32_1b/hardware/rtx4090d/README.md) | MPK | Paged (SM89 PTX) | — | 3.283 | 3.322 | 3.568 | 5.533 |
| [Llama 3.2 3B](../../megakernel_models/llama32_3b/hardware/rtx4090d/README.md) | MAGOS | In-kernel | — | 7.132 | 7.239 | 8.100 | 14.981 |
| [Llama 3.2 3B](../../megakernel_models/llama32_3b/hardware/rtx4090d/README.md) | vLLM | FlashInfer | on | 7.478 | 7.596 † | 8.477 | 15.363 |
| [Llama 3.2 3B](../../megakernel_models/llama32_3b/hardware/rtx4090d/README.md) | SGLang | FlashInfer | on | 7.454 | 7.652 † | 8.473 | 15.393 |
| [Llama 3.2 3B](../../megakernel_models/llama32_3b/hardware/rtx4090d/README.md) | MPK | Paged (SM89 PTX) | — | 7.850 | 7.977 † | 8.837 | 15.728 |

Across all 20 points, MAGOS achieves a **5.74%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.
