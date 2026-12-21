# Qwen3-8B · RTX 5090

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 9.262 / 91.31% | 9.317 / 91.56% | 9.945 / 91.71% | 14.930 / 92.70% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 9.882 / 85.58% | 10.006 / 85.26% † | 10.640 / 85.72% † | 15.684 / 88.24% |
| [SGLang](batch8/baselines/sglang.json) | Triton | on | 9.886 / 85.54% | 10.029 / 85.06% † | 10.677 / 85.42% † | 15.704 / 88.13% |
| [MPK](batch8/baselines/mpk.json) | Paged (SM120 PTX) | — | 10.138 / 83.42% | 10.253 / 83.20% | 10.923 / 83.50% | 16.107 / 85.92% |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **6.53%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.792 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments inherit PyTorch and CUDA from the host. The published runs used NGC PyTorch 25.06.

```bash
magos download qwen3_8b
asset=megakernel_models/qwen3_8b/hardware/rtx5090/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx5090 "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx5090/`. For vLLM, SGLang, and MPK, `--contexts` selects context lengths. MAGOS runs all four together.

## Implementation

Projections read raw row-order dense BF16 weights in 16-row × 1024-column tiles, accumulating alternating column blocks separately before fixed-order reduction of 16 FP32 partials. Gate and up projections reduce and emit SiLU outputs on the same compute threads. Output and down projections accumulate sum-of-squares during residual writeback for the next RMSNorm.

Attention reads history K and V in 64-token blocks (16 KiB per full block). When the tail block contains only the current token, its local softmax weight is 1 and current V is used directly. The last-arriving task merges the two partitions for each `(request, KV head)`.

All four context lengths share one instruction schedule.
