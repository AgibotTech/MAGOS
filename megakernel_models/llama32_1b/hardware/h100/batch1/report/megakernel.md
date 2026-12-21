# Llama 3.2 1B Instruct · H100 SXM

## Batch 1

At 8,192 tokens, MAGOS takes **0.968 ms** per decode step (**84.45% logical MBU**), a **4.71×** speedup over Hazy (4.561 ms) on the same H100 SXM (80 GB). Across all four context lengths, the geometric mean latency reduction relative to the prior MAGOS build is **1.71%**.

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

| Engine | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| MAGOS | 0.873 / 84.44% | 0.873 / 84.57% | 0.876 / 85.31% | 0.968 / 84.45% |
| Hazy | 0.924 / 79.79% | 0.982 / 75.20% | 1.372 / 54.45% | 4.561 / 17.92% |
| Prior MAGOS build | 0.890 / 82.84% | 0.889 / 83.08% | 0.891 / 83.84% | 0.982 / 83.20% |

The [same-GPU measurements](../results.json) record MAGOS under `results`, Hazy under `hazy_same_gpu.cases`, and the prior MAGOS build under `previous_same_gpu.cases`. Using unrounded timings, latency fell by 1.89%, 1.77%, 1.72%, and 1.48% relative to the prior build in order of increasing context length.

Each build ran in two independent processes with tracing disabled. CUDA events covered embedding lookup, hidden-state copy, barrier reset, and all 128,256 logits. Each process ran 25 warmups and three rounds of 31 CUDA Graph replays. We take the median within each round, across rounds, and then across processes. The measurements exclude end-to-end TTFT and TPOT.

Two fresh processes using the public entry point measured 0.8713, 0.8749, 0.8749, and 0.9689 ms. Interleaved runs on a second H100 confirmed gains at all four context lengths. See `public_entry_recheck` and `interleaved_recheck` in the [results](../results.json).

## Effective Changes

All four context lengths share one kernel, 9,348 tasks, and 132 FIFOs. The schedule retains 12 attention partitions per KV head, head-grouped Q/K/V, and longest-first O projection dispatch.

- **DOWN weight prefetch.** On K-splits 2 and 3, the nondependent loader prefetches the first 64 KiB weight tile of each DOWN task into L2. At 8,192 tokens, prefetch alone raised the whole-kernel L2 hit rate from 3.62% to 5.03% and cut median DOWN `dependent_loader` time from 13.76 to 12.13 µs.
- **Queue reordering.** Each layer assigns DOWN tasks in K-split order `1, 0, 3, 2`, preserving row order within each split and worker offsets per layer. The median gap between the first and last DOWN writeback per layer fell from 8.93 to 6.90 µs.
- **FP32 residual accumulation.** O and all four DOWN splits accumulate via TMA into an 8 KiB FP32 residual buffer. Weights, KV, and logits remain BF16. On the same schedule, FP32 accumulation added about 1.0–2.7 µs over BF16 and resolved the per-layer V check failures against Hugging Face SDPA. Logical MBU uses the same payload definition for both builds.

[Schedule](../plan.json) · [Measurements](../results.json)

## Numerics and Multi-Step State

All eight MAGOS logit sets from the timing runs were finite, with maximum absolute error 0.125 and maximum RMSE 0.02815. Six of eight consecutive replay pairs differed bitwise. We repeated two-step decoding 64 times per context (512 steps), checked per-layer K/V writes, and verified that step 2 preserved the prefix and step 1 writes.

In a separate 512-step comparison, all three implementations used the Hugging Face top-1 token from step 1 as the input to step 2. MAGOS passed all 512 steps against Hugging Face. Hazy failed per-layer V checks on 12 steps. All five MAGOS–Hazy V mismatches were among those 12 steps. Both engines matched the reference top-1 token at every step.

[Reproduction](../../README.md#reproduction) · [Same-GPU samples, two-step checks, and three-way comparison](../results.json) · [Original template port](../hazy/)
