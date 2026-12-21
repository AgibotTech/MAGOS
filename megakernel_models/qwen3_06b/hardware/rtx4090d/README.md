# Qwen3-0.6B · RTX 4090D

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 1.550 / 77.21% | 1.729 / 75.15% | 2.598 / 81.39% | 9.504 / 90.89% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 1.800 / 66.49% † | 1.912 / 67.94% | 2.793 / 75.69% | 10.044 / 86.00% † |
| [SGLang](batch8/baselines/sglang.json) | FlashInfer | on | 1.806 / 66.27% † | 1.934 / 67.15% | 2.808 / 75.30% | 9.840 / 87.79% † |
| [MPK](batch8/baselines/mpk.json) | Paged (SM89 PTX) | — | 2.235 / 53.55% † | 2.365 / 54.91% | 3.220 / 65.65% | 10.146 / 85.14% † |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **9.35%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.0081 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments use Python 3.10 via `uv`. See the [RTX 4090D setup notes](../../../../envs/rtx4090d/README.md#environment-and-reproduction).

```bash
magos download qwen3_06b
asset=megakernel_models/qwen3_06b/hardware/rtx4090d/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx4090d "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx4090d/`. Use `--contexts` to select context lengths or `--backend` to override the attention backend for vLLM and SGLang.

## Implementation

Attention writes outputs directly. Each SM executes one FIFO, with 114 workers sharing the same operators and page protocol. The runtime position determines the context length.
