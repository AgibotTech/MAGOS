# G · Analysis

## Measurements

The [results table](../README.md#results) uses the paired verification of `d29` in the [decision log](../log.jsonl) under `repeats.verify-start`.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

### Uninstrumented GPU Decode

[Decision log](../log.jsonl) · [Trial index](index.jsonl)

Same-machine paired timing includes embedding gather, counter reset, and the full VM step. Hybrid state is restored before each replay; each measurement runs 5 warmups and 3 rounds of 11 CUDA event samples, taking the median of the three round medians. HF prefill and state restoration are outside the timed region. Competing processes serialize via `build/runtime/rtx5090.lock` with independent monitoring for external CUDA clients. Entries require repeat-group median spread <= 1.2% per context.

| Context (tokens) | RR (ms) | Selected (ms) | Latency reduction | Logical MBU |
|---:|---:|---:|---:|---:|
| 16 | 6.963 | 5.785 | 16.91% | 81.12% |
| 128 | 6.977 | 5.791 | 16.99% | 81.07% |
| 1,024 | 7.129 | 5.812 | 18.48% | 81.06% |
| 8,192 | 8.349 | 5.975 | 28.43% | 81.04% |

Equal-weight four-context geometric mean speedup is **1.256×** (**1.258×** in a separate independent load interleaved with the remaining finalists). Selection required passing validation and beating `start` at all four contexts, then ranking by four-context geometric mean speedup. [Selection record](finalist-selection.json) (raw `searchwork/` paired and finalist run files `searchwork/runs/d29/verify-start-1/pairs.json` and `searchwork/runs/group-d26-d27-d28-d29-finalists-1795516562332555642/results.json` were pruned for the public release).

### Discriminative Comparisons

| DAG Proposal | Measured Parent | 16 tokens | 8,192 tokens |
|---|---|---:|---:|
| Increase history stripes 4 → 32 only, keeping last-arriver merge (log 1) | start | +423 µs | −773 µs |
| Split each recurrent head into four column ranges (log 11) | start | −784 µs | −765 µs |
| Split history into 32 stripes with per-query-head merge (log 20) | log 2 | −50 µs | −1,247 µs |
| Increase history further to 42 stripes (log 28) | log 26 | +10 µs | −14 µs |

Each row reports candidate latency minus its same-round parent latency, measured independently. [Per-proposal trial index](trials.csv)

### Task Partitioning

- Each beta/decay projection task produces 8 scalar pairs, and each recurrent head waits on its owning task.
- Each recurrent head's 128 value columns are partitioned into 4 non-overlapping ranges. Each task updates its own FP32 state, and the last arriver performs gated RMSNorm over the full head. Linear QKV projections execute depthwise convolution as channels are produced and publish per key-head group to recurrent tasks.
- Each KV head's history is split into 32 stripes, paired with per-query-head merge-and-gate tasks. The current token's KV row has a single writer.
- All projection tasks emit 32 output rows, reading matrices directly along the checkpoint's original dense BF16 rows.

### Diagnostics at 8,192 tokens

| Metric | RR | Selected |
|---|---:|---:|
| NCU whole-kernel duration (ms) | 8.338 | 5.940 |
| NCU total DRAM read+write (GB) | 9.090 | 8.839 |
| NCU mean DRAM bandwidth (GB/s) | 1090.2 | 1487.9 |
| NCU L2 sector hit rate | 11.16% | 6.08% |
| Simulated SM idle fraction | 34.53% | 13.49% |
| Role trace median O-projection dependency wait (µs) | 9.984 | 32.640 |
| Role trace max O-projection dependency wait (µs) | 208.736 | 48.320 |
| Role trace median linear-out dependency wait (µs) | 37.792 | 14.304 |

Baseline simulated interval 32 spans ~200 µs with 154 idle SMs. The first full-attention layer's history span drops from 200.48 to 25.96 simulated µs, reducing midpoint idle SMs from 154 to 42. The first recurrent layer's state-update span drops from 12.56 to 10.98 simulated µs. Simulation estimates timing from nominal bytes and FIFO queues, role waits come from a separate instrumented run, and NCU counters cover the entire steady-state VM launch. (Raw diagnostic artifacts under `searchwork/runs/{000-start,d29}/` were pruned for the public release.)

### Correctness and Reproduction

Validated by reloading the final release asset through the benchmark entrypoint. Full-vocabulary logits are finite across all four contexts. Restored logits, convolution state, and recurrent state replay identically, and historical KV checks pass. Continuous decoding used 8 steps from the 16- and 8192-token prefixes, each synchronized once at the start. [Full results](../asset/results.json)

| Context (tokens) | Max absolute error | RMSE |
|---:|---:|---:|
| 16 | 0.10798 | 0.02319 |
| 128 | 0.08506 | 0.01740 |
| 1,024 | 0.12046 | 0.02285 |
| 8,192 | 0.09748 | 0.01859 |
