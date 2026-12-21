# Llama 3.2 3B · RTX 4090D

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 7.132 / 89.57% | 7.239 / 89.66% | 8.100 / 90.19% | 14.981 / 92.31% |
| [vLLM](batch8/baselines/vllm.json) | FlashInfer | on | 7.478 / 85.42% | 7.596 / 85.44% † | 8.477 / 86.18% | 15.363 / 90.02% |
| [SGLang](batch8/baselines/sglang.json) | FlashInfer | on | 7.454 / 85.70% | 7.652 / 84.81% † | 8.473 / 86.23% | 15.393 / 89.84% |
| [MPK](batch8/baselines/mpk.json) | Paged (SM89 PTX) | — | 7.850 / 81.38% | 7.977 / 81.36% † | 8.837 / 82.67% | 15.728 / 87.93% |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **4.14%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.0081 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments use Python 3.10 via `uv`. See the [RTX 4090D setup notes](../../../../envs/rtx4090d/README.md#environment-and-reproduction).

```bash
magos download llama32_3b
asset=megakernel_models/llama32_3b/hardware/rtx4090d/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx4090d "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx4090d/`. Use `--contexts` to select context lengths or `--backend` to override the attention backend for vLLM and SGLang.

## Implementation

Each warp role polls its own synchronization condition. Each SM executes one FIFO, with 114 workers sharing the same operators and page protocol. The runtime position determines the context length.
