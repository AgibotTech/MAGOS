# Qwen3-4B · RTX 5090

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 5.131 / 87.69% | 5.211 / 87.77% | 5.855 / 88.19% | 10.888 / 90.76% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 5.675 / 79.29% | 5.795 / 78.91% † | 6.432 / 80.27% † | 11.466 / 86.18% † |
| [SGLang](batch8/baselines/sglang.json) | Triton | on | 5.712 / 78.78% | 5.858 / 78.07% † | 6.519 / 79.20% | 11.535 / 85.67% |
| [MPK](batch8/baselines/mpk.json) | Paged (SM120 PTX) | — | 5.964 / 75.44% | 6.081 / 75.21% | 6.739 / 76.62% | 11.876 / 83.21% |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **9.22%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.792 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments inherit PyTorch and CUDA from the host. The published runs used NGC PyTorch 25.06.

```bash
magos download qwen3_4b
asset=megakernel_models/qwen3_4b/hardware/rtx5090/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx5090 "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx5090/`. For vLLM, SGLang, and MPK, `--contexts` selects context lengths. MAGOS runs all four together.

## Implementation

Each KV head runs two parallel sequence partitions, with four query heads sharing 32-token KV pages. Five warps execute Q/K head normalization and RoPE in parallel. Projections read raw dense BF16 weights, staging cross-K partials in BF16 before FP32 reduction.
