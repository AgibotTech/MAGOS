# Llama 3.2 1B Instruct · RTX 5090

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 1.582 / 87.35% | 1.591 / 87.87% | 1.766 / 86.58% | 2.902 / 88.82% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 1.781 / 77.55% | 1.809 / 77.27% | 1.954 / 78.23% | 3.090 / 83.42% |
| [SGLang](batch8/baselines/sglang.json) | Triton | on | 1.764 / 78.32% | 1.805 / 77.45% | 1.958 / 78.08% | 3.110 / 82.89% |
| [MPK](batch8/baselines/mpk.json) | Paged (SM120 PTX) | — | 1.969 / 70.17% | 2.022 / 69.14% | 2.167 / 70.54% | 3.319 / 77.65% |

Across all four context lengths, MAGOS achieves a **10.50%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.792 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments inherit PyTorch and CUDA from the host. The published runs used NGC PyTorch 25.06.

```bash
magos download llama32_1b
asset=megakernel_models/llama32_1b/hardware/rtx5090/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx5090 "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx5090/`. For vLLM, SGLang, and MPK, `--contexts` selects context lengths. MAGOS runs all four together.

## Implementation

32-row × `K=1024` split-K tensor-core matvec. The fixed DAG has 39,761 tasks, and one plan is reused across all four contexts.
