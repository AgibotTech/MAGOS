# GS · Analysis

## Measurements

The [results table](../README.md#results) averages the two [paired measurements](paired-results.json) for `heads-4-lag-2` before computing MBU.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

### Final Configuration

`start` contains 84,456 tasks. The final graph has 53,040 tasks and 9,561,856 dependencies across 170 workers. Verification checked full task coverage, acyclicity of the combined DAG and FIFO graph, and element-for-element agreement between the published graph and runtime-generated instructions, dependencies, and four-context nominal GMEM bytes. [DAG](../kernel/dag.py) · [Final plan](../asset/plan.json)

- Each KV head's history is split from 4 interleaved partitions into 32, with the last-arriving partition merging that head's partials. Tested alone in log 3, this saves ~1.17 ms at 8,192 while adding ~0.03 ms of publication/merge overhead at short contexts.
- In each linear-attention layer, the 64 beta/decay projection rows are split into 4 × 16-row tasks. Each value head's recurrent state is further split across its 128 value columns into 4 × 32-column bands that update independently; the last arriver runs normalization and gating for the head. Log 6 alone saves ~0.77 ms across all four contexts; 2-band and 8-band controls are ~0.38 ms and ~0.17 ms slower than 4 bands, respectively.
- Standard projections use 32-row tiles. Each of SwiGLU's four input groups has 33 × 32-channel tasks and 52 × 24-channel tasks, filling two 170-worker waves with long and short tiles staggered. Linear convolution publishes per input block, and state tasks wait on their key head's Q/K/V, their value head's gate, and published beta/decay.
- The final FIFO advances beta/decay and groups four key heads per group, ordering input projections, convolution, and state updates with a two-group lead between adjacent stages. Relative to log 28 RR, moved slots total 9,312 input-projection, 3,024 convolution, and 768 state-update slots; all other slots and per-worker queue lengths are identical. In independent paired timing, this queue beats same-graph RR across all four contexts. (Ad-hoc schedule generator `local_groups.py` and `searchwork/` raw archives were pruned for the public release.)

### Exclusive Staggered Verification

Each timing process holds the checkout's RTX 5090 file lock, confirms no active GPU compute processes before starting, and polls external PIDs at 0.2 s intervals after each round. Inputs, reference logits, and initial GPU state are fixed; recurrent state, convolution state, and the current KV slot are restored outside the timed region before every replay. Tracing is disabled. End-to-end generation TTFT and TPOT were not collected.

Two independent processes each ran 8 warmups and 6 interleaved rounds of 15 samples per case; the second process reversed context order and round-1 candidate order. Each process computes the median per round and then the median across the six rounds. The table lists both runs and the relative reduction of their mean. Neither process observed any external GPU PID, and the maximum baseline round-median span across all four contexts was 0.123%.

| Context (tokens) | Forward RR / selected (µs) | Reverse RR / selected (µs) | Latency reduction | Logical MBU |
|---:|---:|---:|---:|---:|
| 16 | 6979.57 / 5812.77 | 6983.46 / 5812.72 | 16.74% | 80.74% |
| 128 | 6992.32 / 5815.81 | 6992.90 / 5815.30 | 16.83% | 80.74% |
| 1,024 | 7145.47 / 5835.78 | 7146.50 / 5833.73 | 18.35% | 80.75% |
| 8,192 | 8374.27 / 5995.54 | 8373.50 / 5995.52 | 28.40% | 80.77% |

Candidate selection weighted all four contexts and both independent processes equally. The final geometric mean latency ratio vs `start` is 0.79765 (1.254×), compared to 0.80441 for log 26 mixed-tile RR and 0.80388 for log 28 per-head-publish RR. The final configuration ranked first at every context in both processes.

### Device Counters, Role Trace, and Simulated SM Utilization

Whole-kernel NCU metrics were collected on a single warmed-up, state-restored VM launch. DRAM throughput below comes from measured read+write bytes divided by NCU kernel duration, `issue active` is `smsp__issue_active.avg.pct_of_peak_sustained_active`, and simulated SM idle fraction comes from the DAG, FIFO, and nominal-byte model. Logical MBU above uses the asset's payload definition. [Raw metric summary](paired-results.json)

| Context (tokens) | Plan | DRAM GB/s | DRAM GB/step | eligible warps/SMSP/cycle | issue active | Simulated SM Idle |
|---:|---|---:|---:|---:|---:|---:|
| 128 | start | 1266.77 | 8.833 | 0.20 | 10.79% | 20.97% |
| 128 | Final | 1478.98 | 8.591 | 0.24 | 11.79% | 8.60% |
| 8,192 | start | 1089.94 | 9.098 | 0.18 | 9.77% | 34.53% |
| 8,192 | Final | 1478.78 | 8.855 | 0.25 | 12.40% | 9.16% |

At 8,192 context, `start` simulated interval 71 has 154/170 idle SMs for 200.39 µs; the final graph's top idle interval by idle SM·µs (interval 103) has 42 idle SMs for 26.27 µs. In separate role traces, attention partial consumer warp 0 median span drops from 195.74 to 31.52 µs (128 → 1,024 tasks), and recurrent consumer warp 0 median span drops from 32.16 to 11.36 µs (768 → 3,072 tasks).

At 128 context, whole-kernel local-load sectors fall from 10,329,312 to 983,040; this device-wide counter is not a direct measurement of register spills. For the final local FIFO edit, 128-context simulated makespan is identical to same-graph RR (5,450.08 µs), while hardware decode is ~46 µs faster. Final selection follows uninstrumented independent GPU timing.

### Numerics and Negative Results

Full-vocabulary fixed-position logits are finite across all four contexts with max absolute error 0.12046242 and max RMSE 0.02318536. Restored-state replays match element-for-element and historical KV checks pass. Across 8-step continuous trajectories from contexts 16 and 8,192, each synchronized with HF state once at the start, max absolute error is 0.38570893 and max RMSE is 0.08396178. [Packaged entrypoint results](../asset/results.json)

Logs 0–29 comprise 21 DAG and 8 schedule proposals, each citing its parent's simulated idle intervals, idle SM count, and same-context whole-kernel NCU counters. Shared RMSNorm added synchronization and slowed decode; contiguous history partitioning was 20–31 µs slower than interleaved striping; global reordering on the two-wave MLP graph in log 27 remained 42–46 µs slower than RR in its fastest variant; local rotation in log 29 with zero lead across four heads was ~220 µs slower, and only the two-group lead passed verification. Discrete parameter sweeps, repeat measurements, and diagnostics remain grouped under their original proposal IDs. [Full decision log](../log.jsonl)
