# Qwen3-0.6B · RTX 5090

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 0.880 / 76.54% | 0.978 / 74.71% | 1.476 / 80.60% | 5.453 / 89.11% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 1.274 / 52.87% | 1.346 / 54.28% | 1.842 / 64.58% | 6.212 / 78.22% † |
| [SGLang](batch8/baselines/sglang.json) | FlashInfer | on | 1.338 / 50.33% | 1.452 / 50.34% † | 1.905 / 62.43% | 5.846 / 83.12% † |
| [MPK](batch8/baselines/mpk.json) | Paged (SM120 PTX) | — | 1.501 / 44.87% | 1.601 / 45.63% | 2.120 / 56.10% | 6.192 / 78.48% † |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **27.78%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.792 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments inherit PyTorch and CUDA from the host. The published runs used NGC PyTorch 25.06.

```bash
magos download qwen3_06b
asset=megakernel_models/qwen3_06b/hardware/rtx5090/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx5090 "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx5090/`. For vLLM, SGLang, and MPK, `--contexts` selects context lengths. MAGOS runs all four together.

## Implementation

Batch 8 uses tensor-core matvec for eight requests per decode step and a fixed DAG of 39,960 tasks.

Each warp computes a 64-wide K slice of a 16 × 1024 tile for eight requests, with fixed-order final warp reduction. Two history partitions share a KV head, and the last partition writes the current KV row. The published plan uses one-entry L2 lookahead, parallel Q/K head normalization, and FP32 logits. [Bandwidth measurements](batch8/bandwidth/README.md)
