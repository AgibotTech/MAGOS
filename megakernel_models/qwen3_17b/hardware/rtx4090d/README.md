# Qwen3-1.7B · RTX 4090D

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 4.104 / 83.52% | 4.200 / 84.03% | 5.070 / 85.71% | 11.988 / 90.67% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 4.296 / 79.80% | 4.430 / 79.68% † | 5.308 / 81.86% † | 12.482 / 87.08% † |
| [SGLang](batch8/baselines/sglang.json) | FlashInfer | on | 4.267 / 80.33% | 4.395 / 80.31% | 5.278 / 82.33% † | 12.243 / 88.78% † |
| [MPK](batch8/baselines/mpk.json) | Paged (SM89 PTX) | — | 4.682 / 73.22% | 4.810 / 73.39% | 5.677 / 76.54% | 12.558 / 86.55% |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **3.70%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.0081 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments use Python 3.10 via `uv`. See the [RTX 4090D setup notes](../../../../envs/rtx4090d/README.md#environment-and-reproduction).

```bash
magos download qwen3_17b
asset=megakernel_models/qwen3_17b/hardware/rtx4090d/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx4090d "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx4090d/`. Use `--contexts` to select context lengths or `--backend` to override the attention backend for vLLM and SGLang.

## Implementation

Attention exchanges data through KV page handoff. Each SM executes one FIFO, with 114 workers sharing the same operators and page protocol. The runtime position determines the context length.

Weights for this target must preserve the checkpoint's dense BF16 row order, element encoding, and strides, keeping each matrix's original layout when stacked across layers. Tuning results exclude all weight packing, including lossless packing. The published implementation shares raw BF16 KV cache with HF prefill, and SM89 adaptations live inside this target directory.
