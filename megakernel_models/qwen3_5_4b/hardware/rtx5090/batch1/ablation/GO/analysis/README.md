# GO · Analysis

## Measurements

The [results table](../README.md#results) uses [paired timings](../asset/results.json) under `paired_to_start` for the selected implementation.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

[Selected proposal](proposal.json) · [Nominal byte counts](nominal.json)

The selected configuration follows `start → p01 → p19 → p25 → p27 → p29 → p30`. Gains measured under different parents are not additive. [Start config](../../../config.yaml) · [Final four-context results](../asset/results.json)

### Kernel and simulation results at 8,192 tokens

| Metric | RR | Selected |
|---|---:|---:|
| NCU kernel duration (µs) | 8,363.78 | 5,827.49 |
| DRAM traffic (GB, decimal) | 9.095 | 8.831 |
| DRAM bandwidth (GB/s) | 1,087.4 | 1,515.4 |
| shared load bank conflicts | 14,351,134 | 5,386,462 |
| shared store bank conflicts | 14,112,851 | 2,714,171 |
| local load sectors | 10,329,032 | 0 |
| local store sectors | 3,886,624 | 0 |
| Device L2 hit rate (%) | 11.14 | 6.08 |
| Simulated SM idle fraction (%) | 34.53 | 13.16 |
| Simulated makespan (µs) | 8,045.88 | 5,894.51 |

In baseline simulated interval 32, 154/170 SMs sit idle for 200.39 µs; the role trace shows an attention consumer median span of 203.01 µs. After 32-way history partitioning shortens that stall, the largest simulated gap shifts to the single long beta/decay task, leaving 169 SMs idle in interval 120. Splitting recurrent state heads across columns and splitting beta/decay across rows address parallelism in those two stages.

Expanding standard projection tiles in `p30` increases simulated makespan from 5.873 ms (parent) to 5.895 ms, yet uninstrumented paired decode latency decreases across all four contexts. Selection follows uninstrumented hardware paired latency. NCU metrics are whole-kernel counts; simulated intervals come from fixed RR with the nominal-byte cost model.

In the final role trace, attention splits from 128 long tasks into 1,024 shorter tasks, reducing median consumer span from 203.01 µs to 34.02 µs. Recurrent state splits from 768 tasks into 3,072 tasks, reducing consumer span from 33.57 µs to 10.46 µs and storer writeback span from 21.02 µs to 0.86 µs. These are instrumented per-task spans; decode performance in the README comes from separate uninstrumented runs.

### Rounds and Proposal IDs

The [decision log](../log.jsonl) uses zero-based indices. The figure labels the same entries as rounds 1–30. Each percentage below measures the latency reduction relative to that candidate's parent. Negative values indicate a slowdown. The [selected configuration](proposal.json), `p30`, uses 32-row projections and 16-row beta/decay tiles. Relative to `p29`, it reduces latency by 0.82% at 128 tokens and 0.80% at 8,192 tokens. Raw profiling and timing archives are omitted from the release.

| Round | ID | Type | Parent | Change | 128 tokens | 8,192 tokens |
|---:|---|---|---|---|---:|---:|
| 1 | start | baseline | — | Shared RR baseline | — | — |
| 2 | p01 | DAG | start | Increase history stripes per KV head 4 → 32; last arriver merges global partials directly | +0.20% | +14.45% |
| 3 | p02 | operator | start | Cooperative recurrent-state writeback across 16 consumer warps | +4.07% | +3.33% |
| 4 | p03 | operator | start | Early release of three spare matvec pages | +0.51% | +0.44% |
| 5 | p04 | operator | start | 8 loader lanes issue 8 dense weight-row transfers concurrently | +3.44% | +2.85% |
| 6 | p05 | DAG | start | Expand standard projection output tiles 16 → 32 rows | +2.59% | +2.17% |
| 7 | p06 | operator | start | L2 evict-first hint for streaming projection weights | +3.61% | +1.76% |
| 8 | p07 | DAG | start | Wait on per-input-head ranges in linear-out | +0.03% | +0.14% |
| 9 | p08 | operator | start | Direct contiguous-column recurrent-state read/write within a head | +11.97% | +9.81% |
| 10 | p09 | DAG | start | Four attention partitions each read a contiguous token interval | +0.17% | +4.92% |
| 11 | p10 | DAG | start | Dedicated standalone RMSNorm producer per projection family | -1.54% | -1.23% |
| 12 | p11 | operator | start | Reuse each lane's input fragment in registers across weight rounds | +0.49% | +0.49% |
| 13 | p12 | operator | start | One warp directly loads and reduces a full dense weight row | +2.87% | +2.18% |
| 14 | p13 | operator | start | Replace 4 two-row slots with 8 single-row slots | -0.91% | -0.76% |
| 15 | p14 | DAG | start | Fuse causal convolution into the input-projection storer | -0.08% | -0.02% |
| 16 | p15 | operator | start | Asynchronous bulk writeback of recurrent-state pages | +6.30% | +5.38% |
| 17 | p16 | operator | p01 | Cooperative state writeback on 32-stripe attention graph | +4.72% | +4.56% |
| 18 | p17 | operator | p01 | Weight evict-first on 32-stripe attention graph | +3.97% | +2.54% |
| 19 | p18 | DAG | p01 | Split 64-row beta/decay projection into 4 × 16-row tasks | +3.67% | +3.59% |
| 20 | p19 | DAG | p01 | Split each recurrent state head into 4 independent 32-column tasks | +13.11% | +12.63% |
| 21 | p20 | operator | p01 | Asynchronous state writeback on 32-stripe attention graph | +6.47% | +6.25% |
| 22 | p21 | operator | p17 | Combine asynchronous state writeback with evict-first parent | +4.08% | +4.75% |
| 23 | p22 | operator | p17 | Combine cooperative weight issue with evict-first parent | +3.55% | +3.61% |
| 24 | p23 | operator | p18 | Asynchronous state writeback after beta/decay split | +6.71% | +6.44% |
| 25 | p24 | DAG | p18 | Contiguous history partitions after beta/decay split | +0.13% | +0.44% |
| 26 | p25 | DAG | p19 | Split beta/decay on the column-sharded state graph | +4.30% | +4.30% |
| 27 | p26 | operator | p19 | Cooperative weight issue on the column-sharded state graph | +3.90% | +3.94% |
| 28 | p27 | operator | p25 | Cooperative weight issue with both state and beta/decay splits | +2.08% | +2.07% |
| 29 | p28 | operator | p25 | Weight evict-first with both state and beta/decay splits | +1.01% | +0.09% |
| 30 | p29 | operator | p27 | Weight evict-first combined with cooperative issue and both splits | +1.16% | +0.05% |
