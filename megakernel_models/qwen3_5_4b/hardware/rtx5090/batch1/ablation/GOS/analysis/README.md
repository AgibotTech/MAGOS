# GOS · Analysis

## Measurements

The [results table](../README.md#results) uses the [paired measurements](paired-results.json) for `l28` under `contexts`.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

[Proposal measurements](trials.csv)

Whole-kernel NCU measurements and FIFO simulations (computed from nominal GMEM bytes) use the same asset and context. Role traces are captured in separate instrumented runs; final timings come from uninstrumented paired CUDA event measurements.

| Metric | 128 tokens · RR | 128 tokens · Selected | 8,192 tokens · RR | 8,192 tokens · Selected |
|---|---:|---:|---:|---:|
| NCU duration (ms) | 6.966 | 5.424 | 8.342 | 5.651 |
| DRAM total (GB) | 8.835 | 8.535 | 9.096 | 8.831 |
| DRAM bandwidth (GB/s) | 1268.3 | 1573.6 | 1090.4 | 1562.7 |
| L2 sector hit rate (%) | 11.09 | 6.05 | 11.14 | 5.90 |
| shared load bank conflicts | 14,352,285 | 4,725,534 | 14,356,299 | 4,722,691 |
| shared store bank conflicts | 14,109,509 | 3,459,608 | 14,119,184 | 3,468,780 |
| local load sectors | 10,329,492 | 0 | 10,329,184 | 0 |
| local store sectors | 3,886,660 | 0 | 3,886,660 | 0 |
| long scoreboard / issue active | 3.67 | 2.30 | 3.74 | 2.29 |
| Simulated makespan (ms) | 6.479 | 5.720 | 8.046 | 5.916 |
| Simulated SM idle fraction | 20.97% | 13.10% | 34.53% | 13.49% |

(Raw `searchwork/runs/{000-start,final}/` diagnosis JSONs were pruned for the public release.)

### Idle Intervals and Role Waits

- `start` has 154/170 idle SMs in simulated interval 32, from 601.13–801.52 µs (duration 200.39 µs).
- `l28` has 42/170 idle SMs in simulated interval 35, from 509.41–535.28 µs (duration 25.87 µs).

| Median per task at 8,192 tokens (µs) | RR | Selected |
|---|---:|---:|
| attention partial consumer | 204.224 | 32.256 |
| recurrent update consumer | 33.888 | 11.360 |
| O-projection dependency wait | 9.696 | 34.816 |
| linear-out dependency wait | 38.720 | 6.912 |

When a full-width RMS projection simultaneously holds activations, norm weights, and all weight banks, effective payload share of page-pool capacity increases from 64.10% to 90.91% (stage capacity calculation). Device bandwidth and role spans are measured separately without attributing device-level counters to individual SMs. [Page utilization](page-utilization.json) (raw `searchwork/` role-trace summaries were pruned for the public release).

### Per-Proposal Comparison

Percentages show four-context equal-weight geometric mean latency reduction relative to each proposal's actual parent. Small differences reflect only that screening window. Full structured records are in [log.jsonl](../log.jsonl) (raw `searchwork/runs/l01`–`l29` archives were pruned for the public release).

| Log | ID | Parent | Type | Latency Reduction | Observed Interpretation |
|---:|---|---|---|---:|---|
| 1 | l01 | start | schedule | +3.02% | Unit-cost FIFO matches original RR element-for-element. Discounting sparse stages improves all four contexts on the original graph. |
| 2 | l02 | start | DAG | +3.35% | Splitting beta/decay into grouped publications yields similar gains across all four contexts. |
| 3 | l03 | start | DAG | +10.63% | Four-way column sharding per recurrent head substantially shortens decode at both short and long contexts. |
| 4 | l04 | start | DAG | +4.36% | 32-way history striping gains occur mainly at 8,192, with minimal change at short contexts. |
| 5 | l05 | start | operator | +4.24% | Keeping the baseline graph and RR, alternating four-row banks improves all four contexts. |
| 6 | l06 | start | operator | +11.28% | Direct contiguous-column state read/write beats serialized state writeback on `start`. |
| 7 | l07 | l02 | DAG | +5.23% | History striping with per-query-head merge improves long context most. |
| 8 | l08 | l02 | DAG | +0.74% | Enlarging high-volume projection tiles alone yields a modest gain. |
| 9 | l09 | l02 | DAG | +17.60% | Combining previously verified partitions and larger projection tiles into one RR graph improves all four contexts. |
| 10 | l10 | l02 | schedule | +0.00% | Best transferred schedule cost is roughly flat against parent RR across the four-context geomean. |
| 11 | l11 | l09 | DAG | +0.44% | Fusing convolution into QKV publication saves ~25 µs at each of the four contexts. |
| 12 | l12 | l09 | operator | +1.16% | Direct state read/write continues to help on the wider graph. |
| 13 | l13 | l09 | operator | +2.73% | Larger projection tiles on the wider graph still benefit from two alternating banks. |
| 14 | l14 | l09 | operator | +0.42% | Low L2 retention priority on streamed reads improves short contexts but regresses at 8192. |
| 15 | l15 | l09 | schedule | -10.96% | Transferred two-heap prices regress after repartitioning; all tested settings are slower than RR. |
| 16 | l16 | l09 | schedule | -0.45% | Readiness-aware placement shortens modeled makespan, but the best hardware configuration remains slightly slower than RR. |
| 17 | l17 | l13 | operator | +0.96% | Combining direct state updates with the two-bank pipeline reduces latency further across all four contexts. |
| 18 | l18 | l13 | operator | +0.52% | Lowering weight L2 retention helps short contexts but is slightly slower at 8192. |
| 19 | l19 | l13 | DAG | -0.56% | Packing 340 SwiGLU tasks per layer into two full waves adds handoffs and slows measured decode. |
| 20 | l20 | l13 | operator | +1.12% | Three banks increase weight prefetch lead and speed up all four contexts on the original state operator. |
| 21 | l21 | l13 | operator | -0.44% | Merging four rows into one transaction complicates cross-page per-row release and regresses across all four contexts. |
| 22 | l22 | l13 | operator | +0.12% | 3D TMA on 32 stripes mainly shortens long context, staying roughly flat at short contexts. |
| 23 | l23 | l17 | operator | +0.40% | Direct state updates with three banks still help, though by less than on the original state operator. |
| 24 | l24 | l23 | DAG | +1.61% | Fusing convolution eliminates standalone convolution tasks and reduces latency further across all four contexts. |
| 25 | l25 | l23 | operator | -0.01% | Reloading state to shorten register lifetimes is roughly neutral on hardware. |
| 26 | l26 | l24 | operator | +0.48% | Geomean selects evict-first across all projections; short-context gains outweigh the small 8,192 regression. |
| 27 | l27 | l24 | schedule | -0.04% | Local FIFO reordering of linear inputs and state yields no reproducible timing gain. |
| 28 | l28 | l26 | operator | +0.28% | Four warp groups merging query outputs beat two groups and outperform the original per-coordinate reduction across all four contexts. |
| 29 | l29 | l28 | operator | -0.19% | Swept descriptor dimensionality, issue lanes, bank length, and L2 promotion granularity; long context can improve, but the best four-context variant remains slightly slower than its parent. |

### Provenance and Timing Boundaries

GOS started from a local dereferenced copy of `start` and reused tested components from sibling ablation groups, including history striping, state column sharding, fused convolution, and dual-bank transfers. All GOS candidates were regenerated, logged, and measured locally. Triple-bank projections, two-wave mixed SwiGLU tiles, parallel query reduction, and their combinations were evaluated independently here, with each staged graph or operator edit compared against its own parent.

Candidates were screened by four-context equal-weight geometric mean via interleaved replay inside shared-weight CUDA graphs; final ABBA and BAAB runs reloaded standalone `start` and release implementations. Locks, GPU compute-process checks, and raw per-window samples were archived under `searchwork/` (pruned for the public release). Full state and continuous decoding were verified independently via the release benchmark entrypoint.

In log 16, readiness-aware scheduling lowered 8,192 simulated makespan from 5917 to 5913 µs, but the best measured variant was slower than parent RR on hardware, so RR was retained.

In log 23, the triple-bank implementation recorded 3.9M whole-kernel local load sectors; adding fused convolution in log 24 reduced this whole-kernel count to zero, and four-context paired repeat measurements confirmed the speedup.

The first reverse-order measurement of the release package hit a CuTe compile error introduced during comment cleanup and produced no valid samples. After freezing the source, the repeat measurement succeeded, and both release-entrypoint verifications produced identical per-position logit errors and continuous-decode outputs.
