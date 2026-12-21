# Llama 3.2 1B Instruct · RTX 4090D

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 2.759 / 89.02% | 2.773 / 89.61% | 2.999 / 90.62% | 4.959 / 92.39% |
| [vLLM](batch8/baselines/vllm.json) | FlashInfer | on | 3.006 / 81.68% | 3.052 / 81.43% | 3.301 / 82.33% | 5.281 / 86.77% |
| [SGLang](batch8/baselines/sglang.json) | Triton | on | 2.950 / 83.24% | 3.011 / 82.54% | 3.250 / 83.62% | 5.233 / 87.56% |
| [MPK](batch8/baselines/mpk.json) | Paged (SM89 PTX) | — | 3.283 / 74.81% | 3.322 / 74.81% | 3.568 / 76.18% | 5.533 / 82.82% |

Across all four context lengths, MAGOS achieves a **7.34%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.0081 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments use Python 3.10 via `uv`. See the [RTX 4090D setup notes](../../../../envs/rtx4090d/README.md#environment-and-reproduction).

```bash
magos download llama32_1b
asset=megakernel_models/llama32_1b/hardware/rtx4090d/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx4090d "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx4090d/`. Use `--contexts` to select context lengths or `--backend` to override the attention backend for vLLM and SGLang.

## Implementation

Attention and downstream tasks are scheduled by output head tile. Each SM runs one FIFO, with 114 workers sharing the same operators and page protocol. The runtime position determines the context length.

Projections read raw Hugging Face BF16 matrices directly. Activations use the default L2 cache policy, while weight loads set per-tile eviction priority. Attention loads 64 history tokens per iteration and computes QK and PV on BF16 Tensor Cores with FP32 accumulation.
