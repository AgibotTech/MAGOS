# OS · Analysis

## Measurements

The [results table](../README.md#results) averages the two timing orders in the [decision log](../log.jsonl) under `independent_vs_start` before computing MBU.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

### Selected Changes

Projection loads use two alternating four-row buffers, four loader lanes issue dense BF16 row copies in parallel, and streaming weights carry an L2 evict-first hint. Recurrent state is read and written directly by consumers: eight adjacent lanes map to adjacent columns, with four lanes cooperatively reducing each column. A two-pass loop computes predictions and then updates state, reloading the matrix on the second pass to shorten intermediate register lifetimes.

The scheduler computes backward critical-path priority from four-context mean nominal bytes and incorporates predecessor ready times into worker availability when placing tasks. Actual placement costs and queues are stored in [plan.json](../asset/plan.json).

`start` is log 0. Of the 29 tuning decisions, 23 modify operators and 6 modify the schedule plan. Parameter sweeps, repeat measurements, and diagnostics are grouped under their original decision IDs.

### Reproduction and Evidence

Two independent processes measured interleaved runs in opposite orders, with 5 warmups and 3 rounds of 11 CUDA event samples per branch. Table values take each branch's round median and aggregate across both orders and both processes. Timing covers fixed-position embedding gather, counters, and the full VM with tracing disabled; HF prefill and state restoration are outside the timed region. Generation TTFT and TPOT were not measured.

Every GPU session used for comparison or diagnosis held `build/runtime/rtx5090.lock` and polled for external compute processes; sessions with competing activity were discarded and re-queued. All fixed-position logits are finite, restored replays match element-for-element, and historical KV checks pass. Both continuous decode runs used 8 steps, starting from contexts 16 and 8192.

In the 8,192 baseline role trace, attention consumers have a median span of ~202 µs; the 154 idle SMs in simulated interval 32 reflect the fixed four-partition parallelism. Output projections following linear recurrent state also wait on page handoffs, with a 50.69 µs median first-page wait across 768 adjacent state → linear-out instructions (instrumented).

| Kernel metrics at 8,192 tokens | RR | Selected |
|---|---:|---:|
| `dram_GB_s` | 1,086.88 | 1,235.45 |
| `dram_total_bytes` | 9,090,016,256.00 | 8,850,514,432.00 |
| `duration_us` | 8,363.39 | 7,163.78 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | 14,342,890.00 | 1,423,004.00 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` | 14,118,504.00 | 2,050,114.00 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` | 10,329,588.00 | 1,499,068.00 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` | 3,886,656.00 | 1,539,892.00 |
| `lts__t_sector_hit_rate.pct` | 11.15 | 10.17 |

Simulated total SM idle fraction drops from 34.53% to 27.31%. Whole-kernel counters are device-wide aggregates.

### Decision Log

| ID | Type | Parent | Paired Latency Delta¹ | Experiment |
|---|---|---|---:|---|
| 1 | schedule | start | -1.36% | Use backward critical-path rank and least-loaded placement to advance attention prerequisites; test unit, bytes, and discrete opcode costs in one search. |
| 2 | operator | start | -5.90% | Replace the 512 scalar warp-store rounds per head with eleven bulk page stores; wait for completed writes before output publication. Trace median state storer span was 52.54 us. |
| 3 | operator | start | +1.78% | Load valid strided historical K and V rows into consumer registers; eliminate per-chunk copy/return handshakes while keeping partition membership and reduction grouping. Attention spans about 202 us at 8192. |
| 4 | operator | start | +0.03% | Map the next norm-weight and first two ring pages onto the previous matvec spare pages. Test whether early first-copy issue shortens the 17.22 us UpGate loader span. |
| 5 | operator | start | -2.56% | Give each two-row weight slot an independent empty barrier with four warp arrivals, so slot zero can refill while later slots are computing. |
| 6 | operator | start | -0.44% | Keep each lane’s immutable activation vectors in registers across weight-ring rounds and release page zero before computing the dot products; check spill costs against shared reads saved. |
| 7 | operator | start | -2.91% | Give streaming projection weight-row copies evict-first L2 priority to preserve recently reused activations and partials at the observed 11.15% whole-kernel L2 hit rate. |
| 8 | operator | start | -3.48% | Issue the eight independent dense row transfers from eight loader lanes after one common empty wait, with four lanes arming the slot barriers. |
| 9 | operator | start | -0.15% | Fill the 6144-byte K/V pages with twelve 512-byte rows per internal batch; amortize each bank handshake over three warp-local tokens instead of two. Keep all 4 partitions and task IDs. |
| 10 | operator | start | +1.38% | Use the verified periodic layer pattern and single stack group to replace repeated layer lookup branches with arithmetic for weight/state addressing. |
| 11 | operator | start | -2.88% | Assign a full projection row to each consumer warp and use coalesced 16 B global loads directly. Test whether removing ring traffic pays for increased issue pressure and the changed FP32 reduction tree. |
| 12 | operator | start | -8.23% | Map eight contiguous state columns to adjacent consumer lanes. Consumers read, update and store their recurrent elements directly and reduce across four lanes, removing the page staging and scalar storer loop. |
| 13 | operator | start | -0.29% | Have the nondependent loader look one FIFO entry ahead and prefetch contiguous LM and UpGate weight tiles into L2 before the next page handoff. |
| 14 | operator | start | -0.07% | Initialize independent opcode semaphores concurrently in controller lanes using the existing parallel-init callback; reduce serial setup time between instruction slots. |
| 15 | operator | start | +1.70% | Return unused matvec and linear pages from different storer lanes in parallel via the existing VM release_pages helper, shortening serial storer entry. |
| 16 | operator | start | -0.06% | Use a warp reduction to combine the sixteen RMS partials in each warp instead of sixteen sequential scratch loads and adds. Check the rounding change against HF. |
| 17 | schedule | start | -3.68% | Charge simulated dependency waiting to each worker heap tail when placing critical-path tasks; compare mean-byte and instrumented consumer-span weights under one readiness-aware heuristic. |
| 18 | operator | OS-02 | -2.31% | Copy each contiguous pair of dense full-width rows in one transfer into its two acquired identity-mapped pages. The strided projections keep their single-row transfers. |
| 19 | operator | OS-02 | +0.68% | Warm strided K/V history in L2 ahead of the next shared-bank wait. Compare two and eight internal chunks of lead in the 154-idle-SM attention interval. |
| 20 | operator | OS-02 | -0.29% | Pipeline the strided attention history through three banks. Reuse pages six and seven for the third bank and synchronize all consumers before the same pages become merge scratch. |
| 21 | schedule | start | -0.33% | Move the unusually long beta/decay projection earlier in its existing FIFO and interleave independent convolution with z projections across workers. Test lead on zero, half or all conv FIFOs. |
| 22 | schedule | start | +0.10% | Advance each already-produced Down chunk among future UpGate tasks within the same worker. Sweep how many future UpGate chunks stay ahead to balance wait against prefetch. |
| 23 | operator | OS-02 | -4.63% | Reorganize the eight existing weight pages into two alternating four-row banks. Four loader lanes issue asynchronously; consumers can drain one bank as the next fills. |
| 24 | operator | OS-12 | -6.45% | On coalesced recurrent-state IO, test whether low-retention projection reads can be issued fast enough by a parallel loader. Compare parallel rows, slot-level refill, paired rows and alternating-bank implementations under the same cache policy. |
| 25 | operator | OS-12 | +3.98% | Let the independent loader hand back all twelve unused recurrent-state pages immediately. The next projection can fetch its weights while the consumer still updates state directly. |
| 26 | operator | OS-12 | -2.31% | Roll the two recurrent passes and reload each state element in the update pass to shorten the live register set. Test the local-sector cost against the extra cache reads. |
| 27 | schedule | OS-12 | -4.59% | Keep backward priorities based on nominal bytes, price worker availability separately. Test a fixed issue cost per task and discounted sparse attention/state stages on the coalesced-state kernel, including direct transfer of the OS-17 plan. |
| 28 | operator | OS-12 | -8.37% | Cross streaming four-row weight banks with the rolled two-pass recurrent update, both developed against OS-12. Measure all four cells at the same RR plan to test their interaction in the compiled VM. |
| 29 | schedule | OS-28 | -1.91% | Transfer the measured readiness-aware queues onto the joint weight/state operator. Vary placement costs for streaming weights and the lower-pressure state loop, preserve critical-path priorities, and time distinct FIFOs shortlisted by short/long-context simulation. |

¹ Equal-weight geometric mean across contexts relative to each row's actual parent; negative values indicate latency reduction. Discrete parameters, simulations, and repeat timings for a proposal share one ID.

### Paired Reductions Across Independent Processes

Raw `searchwork/runs/final/{forward,reverse}.json` archives were pruned for the public release.

| Run | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| `forward.json` | 18.83% | 18.71% | 18.06% | 14.35% |
| `reverse.json` | 18.85% | 18.75% | 18.03% | 14.36% |

### Simulation vs. Hardware Timing

At 8,192 context, simulation predicts 7195.6 µs for the transferred queue and 7247.5 µs for the selected queue, whereas uninstrumented hardware measurements on the same kernel give 7183.7 µs and 7172.6 µs, respectively. Final queue selection follows uninstrumented four-context hardware measurements.
