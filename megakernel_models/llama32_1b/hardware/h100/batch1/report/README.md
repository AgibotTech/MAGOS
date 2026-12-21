# Llama 3.2 1B Instruct · H100 SXM

## Batch 1

At 8,192 tokens, MAGOS takes **0.968 ms** per decode step (**84.45% logical MBU**), a **4.71×** speedup over Hazy (4.561 ms) on the same H100 SXM (80 GB).

## Current Measured MBU vs. Hazy Baseline

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**. Both engines use CUDA Graph replay on all 132 SMs. Nominal bandwidth is 3,352.3 GB/s.

| Engine | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| MAGOS | 0.873 / 84.44% | 0.873 / 84.57% | 0.876 / 85.31% | 0.968 / 84.45% |
| Hazy | 0.924 / 79.79% | 0.982 / 75.20% | 1.372 / 54.45% | 4.561 / 17.92% |

[Full timings and multi-step checks](megakernel.md) · [Same-GPU measurements](../results.json) · [MAGOS plan](../plan.json) · [Original Hazy plan](../hazy/plan.json) · [Reproduction](../../README.md#reproduction)

## Historical Comparison

This earlier experiment compared the prior MAGOS build with Hazy before MAGOS added DOWN weight prefetch, K-split reordering, and FP32 residual accumulation. Hazy used one attention partition per KV head and a round-robin schedule. MAGOS used 12 partitions per KV head. The table reports logical MBU from that experiment. The [same-GPU comparison](megakernel.md) remeasured both builds alongside the current release.

| Engine | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| Prior MAGOS build | 83.01% | 83.14% | 83.86% | 83.09% |
| Hazy | 80.11% | 75.48% | 54.56% | 17.88% |

At 8,192 tokens, full decode took 0.9837 ms for the prior MAGOS build and 4.5708 ms for Hazy. The historical figures retain the precision of the original measurement summary.

### Contemporaneous Hazy Baseline Measurements

| Metric | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| Full decode latency (ms) | 0.9205 | 0.9784 | 1.3697 | 4.5708 |
| Kernel-only MBU | 80.24% | 75.98% | 54.89% | 17.89% |

Two independent processes replayed CUDA Graphs from the input token to all 128,256 logits. All eight logit sets were finite, with maximum absolute error 0.21875 and maximum RMSE 0.04143. All eight consecutive replay pairs differed bitwise.
