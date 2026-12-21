# Llama 3.1 8B · RTX 5090

## Batch 8

Eight requests share one GPU with BF16 weights and KV cache. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

Both vLLM and SGLang use full CUDA Graph replay. Each engine uses one configuration across all four context lengths. Follow the engine links for timings and numerical checks.

| Engine | Attention backend | `torch.compile` | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---|:---:|---:|---:|---:|---:|
| [MAGOS](batch8/results.json) | In-kernel | — | 9.020 / 92.96% | 9.096 / 92.91% | 9.686 / 92.66% | 14.130 / 93.20% |
| [vLLM](batch8/baselines/vllm.json) | Triton | on | 9.703 / 86.42% | 9.813 / 86.12% † | 10.378 / 86.48% † | 14.855 / 88.65% † |
| [SGLang](batch8/baselines/sglang.json) | Triton | on | 9.666 / 86.75% | 9.790 / 86.32% † | 10.368 / 86.57% † | 14.845 / 88.71% † |
| [MPK](batch8/baselines/mpk.json) | Paged (SM120 PTX) | — | 9.987 / 83.96% † | 10.139 / 83.35% | 10.716 / 83.75% | 15.246 / 86.38% |

† Failed the numerical check against the Hugging Face reference. All timings are included.

Across all four context lengths, MAGOS achieves a **6.72%** geometric mean throughput gain over the faster of vLLM and SGLang at each point.

[Logical MBU](../../../metrics.py) counts projection and LM-head weights once per batch, plus KV history and one input embedding per request. Nominal bandwidth is 1.792 TB/s.

[Configuration](batch8/config.yaml) · [Task graph](batch8/dag.json.xz) · [Schedule](batch8/plan.json) · [Fixed inputs](batch8/baselines/inputs.json) · [Reference logits](batch8/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS and MPK environments inherit PyTorch and CUDA from the host. The published runs used NGC PyTorch 25.06.

```bash
magos download llama31_8b
asset=megakernel_models/llama31_8b/hardware/rtx5090/batch8
for engine in megakernel vllm sglang mpk; do
    envs/setup.sh rtx5090 "$engine" || break
    magos benchmark "$asset" "$engine"
done
```

Use `--model` for a local checkpoint or Hugging Face repo ID, or set `$MAGOS_MODEL_DIR`. Use `--print-command` to inspect a run or `--output` to change the default output directory under `build/runs/rtx5090/`. For vLLM, SGLang, and MPK, `--contexts` selects context lengths. MAGOS runs all four together.

## Implementation

64-row × `K=512` split-K tensor-core matvec reads checkpoint-order dense BF16 weights directly. Input embeddings, LM head, and BF16 KV stay in device memory. Cross-CTA partials are staged in FP16. The last-arriving warp reads eight K-splits per group and accumulates in FP32 in fixed order.

All four contexts (16, 128, 1,024, and 8,192 tokens) share 233,121 tasks and one 170-worker FIFO plan.
