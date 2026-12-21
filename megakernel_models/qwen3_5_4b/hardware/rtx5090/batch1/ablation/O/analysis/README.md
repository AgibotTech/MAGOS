# O · Analysis

## Measurements

The [results table](../README.md#results) uses the independent paired timings for `op29` in [Final Verification](#final-verification).

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

### Final Verification

In recurrent state updates, adjacent lanes process adjacent value columns and the storer writes back asynchronously per shared page. Dense BF16 projections alternate loading and computing across two four-row banks while reading original checkpoint rows. Full banks of historical K/V issue one strided 3D TMA load each, while tail banks load valid rows only; descriptors are constructed with the KV buffer, keeping the same four token partitions as `start`.

All four contexts share one implementation over 84,456 tasks and 170 RR FIFOs, reusing the DAG, compressed payload, and plan directly from `start`. The pairing harness verifies encoded GPU instruction queues element-for-element. Initial screening compares each candidate against its same-session parent with equal weight across all four contexts, followed by reverse-interleaved verification of the selected `op29` against `start` in a fresh process. Each table entry is the median of four round medians (11 samples per round, 5 warmups). Convolution state, recurrent state, and the current KV row are restored before each replay. CUDA events cover only embedding gather, counter reset, and the full VM, with tracing disabled. A separate standard asset entrypoint run measured 16 → 6.1061 ms, 128 → 6.1180 ms, 1,024 → 6.2269 ms, and 8,192 → 7.1125 ms. [Standard entrypoint](../asset/results.json) (raw `searchwork/runs/op29/independent/results.json` was pruned for the public release).

| Context (tokens) | RR (ms) | Selected (ms) | Latency reduction | Logical MBU |
|---:|---:|---:|---:|---:|
| 16 | 6.9602 | 6.1112 | 12.20% | 76.80% |
| 128 | 6.9748 | 6.1231 | 12.21% | 76.68% |
| 1,024 | 7.1332 | 6.2321 | 12.63% | 75.60% |
| 8,192 | 8.3477 | 7.1163 | 14.75% | 68.05% |

All tuning pairs acquired the shared RTX 5090 lock and polled other CUDA compute processes via NVML. Any run where external compute activity was detected, where control round-median spread exceeded 1.5%, or where the control drifted more than 1.8% from prior measurements of that version was re-measured under the same proposal ID. Maximum control round-median spread in the independent verification run was 0.11%. GPU decode is reported separately from end-to-end generation TTFT/TPOT, which were not collected. (Ad-hoc harness scripts `searchwork/paired.py` and `searchwork/quiet.py` were pruned for the public release.)

### HF Full Logits and State

| Context (tokens) | Max absolute error | RMSE |
|---:|---:|---:|
| 16 | 0.101873 | 0.020288 |
| 128 | 0.081142 | 0.017062 |
| 1,024 | 0.103939 | 0.019817 |
| 8,192 | 0.094823 | 0.017841 |

Outputs across all four contexts are finite, restored logits, convolution state, and recurrent state match element-for-element, and historical KV remains unchanged. Continuous decoding used 8 steps from the 16- and 8192-token prefixes without intermediate state resynchronization. [Step-by-step results](../asset/results.json)

### Simulation, Role Traces, and NCU

At context 128, simulated interval 120 has 169/170 idle SMs; at context 8,192, interval 32 spans model time 601.13–801.52 µs with 154 idle SMs. Under the fixed plan, parent and selected versions share identical simulated intervals. In fine-grained role traces of `start` at 8,192, the attention consumer-0 math segment median is 189.15 µs and the recurrent-state storer writeback median is 21.02 µs (instrumented).

| Context (tokens) | Whole-Kernel NCU Metric | RR | Selected |
|---:|---|---:|---:|
| 128 | DRAM GB/s | 1,264.5 | 1,447.6 |
| 128 | Standard global-store sectors | 1,804,928 | 232,064 |
| 128 | shared load bank conflicts | 14,326,836 | 2,623,598 |
| 128 | shared store bank conflicts | 14,120,418 | 3,345,022 |
| 128 | local load sectors | 10,329,312 | 10,617,576 |
| 128 | local store sectors | 3,886,672 | 6,685,088 |
| 8,192 | DRAM GB/s | 1,089.7 | 1,284.2 |
| 8,192 | Standard global-store sectors | 1,804,928 | 232,064 |
| 8,192 | shared load bank conflicts | 14,320,467 | 2,618,717 |
| 8,192 | shared store bank conflicts | 14,104,929 | 3,344,607 |
| 8,192 | local load sectors | 10,329,312 | 10,617,576 |
| 8,192 | local store sectors | 3,886,672 | 6,685,088 |

Counters above are device-wide aggregates for a single complete steady-state kernel launch. Standard global-store sectors count the LSU path; per-page asynchronous bulk writebacks take a separate path. Local sectors record all local-memory accesses, including thread-private data, and cannot be read directly as register spills.

### Proposal Results

Each context column gives same-session latency reduction relative to that row's parent (positive is faster). Full status, raw four-context samples, and logit metrics are in [log.jsonl](../log.jsonl).

| Log | Parent | Operator Change | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens | Outcome |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | start | Load 12 KV tokens per internal batch within each history partition to fill 6144-byte pages and reduce 8-token dual-bank handoffs. | -0.08% | -0.05% | +0.04% | +0.52% | measured |
| 2 | start | Read partition historical KV directly with consumer 16B vectors, removing per-8-token page waits/releases while keeping partition membership and merge unchanged. | +0.07% | -0.05% | -0.44% | -3.30% | reverted |
| 3 | start | Replace 512-way static unrolling in the recurrent-state storer with a bounded loop to test whether smaller code size lowers register pressure and local traffic. | +4.56% | +4.59% | +4.49% | +3.81% | measured_improvement |
| 4 | start | Compute weight row indices directly from the verified 3:1 layer layout and single stack group to shorten dynamic layer selection before each loader copy. | -1.43% | -1.38% | -1.40% | -1.50% | reverted |
| 5 | start | Give each of the four weight slots an independent EMPTY barrier so a slot can refill once its four readers finish a row pair. | +2.56% | +2.59% | +2.50% | +2.21% | measured_improvement |
| 6 | start | Use eight lanes of the loader warp to issue all eight TMA row loads concurrently, reducing lane-0 serial issue and per-page waits. | +3.65% | +3.58% | +3.48% | +2.69% | measured_improvement |
| 7 | start | Load each consumer's activation vector into registers before the weight ring to reuse across rows, testing shared-read savings vs register pressure. | -0.03% | -0.04% | -0.05% | -0.15% | reverted |
| 8 | start | Use a single-warp tree reduction over the 16 warp partials for projection RMS stage-2 sum, shortening per-lane sequential loads and adds. | +0.11% | +0.11% | +0.10% | +0.12% | measured_improvement |
| 9 | start | Pre-resolve the two dense base addresses for the first and second halves of each projection tile, hoisting opcode/stack dispatch and base math out of the per-row loop. | +2.84% | +2.83% | +2.78% | +2.24% | measured_improvement |
| 10 | start | Release unused projection pages from distinct storer lanes, removing per-page waits and repeated warp syncs during release. | -1.59% | -1.59% | -1.51% | -1.27% | reverted |
| 11 | start | Issue one bulk S2G transfer per shared state page from the storer; consumers fence before publication and storer waits for completion before releasing pages and publishing. | +6.28% | +6.27% | +6.10% | +5.22% | measured_improvement |
| 12 | start | Distribute coalesced writeback of a full recurrent-state head across its 16 active consumer warps; storer still runs gated output and publication. | +4.06% | +3.98% | +3.90% | +3.22% | measured_improvement |
| 13 | start | Assign each group of 8 adjacent lanes to adjacent value columns in the recurrent operator, replacing 32-lane strided shared access with four-way row reductions. | +1.56% | +1.51% | +1.44% | +1.29% | measured_improvement |
| 14 | start | Within the fixed 8-row projection ring, assign two warps per row (half-row dot products each) to cut per-row warp reductions and partial stores. | +0.60% | +0.62% | +0.60% | +0.51% | measured_improvement |
| 15 | start | Switch projection shared partials to quarter-major layout so adjacent storer lanes read adjacent output rows simultaneously. | -0.14% | -0.13% | -0.14% | -0.06% | reverted |
| 16 | op03 | On the bounded-storer parent, map the three early-released spare projection pages to the next task's norm and first weight pair for cross-instruction prefetching. | +0.99% | +0.93% | +0.91% | +0.79% | measured_improvement |
| 17 | op03 | Initialize dynamic barriers per lane via the shared controller's operator callback to shorten serial setup before loader entry. | +0.02% | +0.04% | +0.06% | -0.01% | measured |
| 18 | op03 | Add `evict_first` on single-pass streamed dense projection weight TMAs to test L2 retention of hot activations and state. | +0.82% | +0.76% | +0.58% | +0.14% | measured_improvement |
| 19 | start | Load eight strided KV rows per fixed partition with one 3D TMA descriptor; keep valid-row loads for tails to target the hot attention window. | -0.29% | -0.22% | +0.35% | +4.51% | measured |
| 20 | op03 | Pack full dense row pairs in adjacent physical pages and fetch two rows with one TMA; keep single-row loads for short K chunks and non-adjacent pages. | +2.24% | +2.16% | +2.12% | +1.82% | measured_improvement |
| 21 | op03 | Assign one full dense projection row per consumer warp with direct 16B loads from the BF16 matrix, replacing weight-ring handoffs with 16 warps per tile. | +2.29% | +2.24% | +2.16% | +1.67% | measured_improvement |
| 22 | start | Emit a predicate-free online softmax fast path for full KV banks while retaining boundary checks on partial banks. | +0.13% | +0.15% | +0.13% | +0.02% | measured |
| 23 | op03 | Reorganize the eight projection weight pages into two four-row banks so consumers compute one bank while the loader fills the next, releasing each bank independently. | +4.51% | +4.53% | +4.41% | +3.55% | measured_improvement |
| 24 | start | Expand historical KV from two banks to three by borrowing two trailing staging pages until all 16 consumers finish history reads, testing long-context overlap. | -0.01% | +0.01% | +0.09% | +0.73% | measured |
| 25 | op11 | Combine 8-lane concurrent weight TMA issue with per-page bulk state writeback to test whether serial-work cuts in separate roles stack. | +3.69% | +3.66% | +3.57% | +2.86% | measured_improvement |
| 26 | op11 | Apply the 8-adjacent-column lane layout on the bulk state writeback path to cut state-page bank conflicts while keeping per-thread fences before async writeback. | +1.85% | +1.86% | +1.83% | +1.56% | measured_improvement |
| 27 | op11 | Overlap projection loads and compute with two four-row banks on top of async state writeback, testing critical-path gains over 8-row joint handoffs. | +4.63% | +4.71% | +4.56% | +3.72% | measured_improvement |
| 28 | op26 | Combine the dual four-row bank projection pipeline with adjacent-column bulk state writeback, testing whether gains stack despite elevated local traffic. | +4.68% | +4.60% | +4.48% | +3.64% | measured_improvement |
| 29 | op28 | Add read-only 3D TMA descriptors for per-bank K/V loads across the four original partitions on top of dual-bank projections and contiguous-column state to shorten the 154-idle-SM attention window. | -0.04% | +0.00% | +0.75% | +5.22% | selected |
