# S · Analysis

## Measurements

The [results table](../README.md#results) uses the [selected plan measurements](../asset/results.json) in `results`. The paired comparison below records a separate run.

[Configuration](../asset/config.yaml) · [Schedule](../asset/plan.json) · [Validation](../asset/results.json) · [Decision log](../log.jsonl)

## Supporting evidence

The selected plan, `024-dense-address-wave / stride5`, reduced latency by **5.39%** relative to RR in the paired comparison. One plan covers contexts 16, 128, 1,024, and 8,192; all 84,456 tasks, 170 worker FIFOs, original operators, and DAG are verified. [Execution plan](../asset/plan.json) · [Measured results](../asset/results.json)

In the combined plan, linear layers place beta/decay projections on dedicated queues, full attention interleaves QKV row tiles by KV head, and MLP layers keep byte-weighted two-heap FIFOs. The final `stride5` pass reorders tile IDs with a coprime stride within projection tasks that share identical input and successor gates. Every worker keeps the same opcode and nominal-byte sequence, and weights remain in checkpoint dense BF16 row order. Simulated makespans at 128 and 8,192 are identical to the parent plan; the additional gain comes from hardware execution behavior.

| Context (tokens) | RR (ms) | Selected (ms) | Latency reduction |
|---:|---:|---:|---:|
| 16 | 6.9801 | 6.5874 | 5.63% |
| 128 | 6.9966 | 6.6016 | 5.65% |
| 1,024 | 7.1537 | 6.7574 | 5.56% |
| 8,192 | 8.3854 | 7.9897 | 4.72% |

In the first finalist round, the combined plan `combo_all` reduced latency by 4.58% over RR. In the final confirmation round comparing `combo_all` head-to-head with remaining candidates, the selected plan beat `combo_all` by +0.82% (equal-weight). To guard against timing noise, replacement required beating `combo_all` by at least 0.15% in independent confirmation, winning at least 4 of 5 rounds, and regressing no single context by more than 0.15%.

Paired numbers linearly interpolate bracketing RR controls and take per-round medians. Final confirmation ran 5 rounds with 5 warmups and 11 samples per block, shuffling candidate order per round with a fixed seed. CUDA events cover embedding gather, counter reset, and full decode; restoring fixed HF state is outside the timed region. Generation TTFT and TPOT were not collected.

### GPU and Simulation Evidence

| Context (tokens) | Plan | DRAM GB/s | DRAM GB | long scoreboard | L2 hit | Simulated Makespan (µs) | Simulated SM Idle |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | RR | 1263.3 | 8.836 | 7.82% | 11.10% | 6479.2 | 20.97% |
| 128 | stride5 | 1337.5 | 8.833 | 8.26% | 11.02% | 5744.5 | 10.86% |
| 8,192 | RR | 1089.4 | 9.097 | 7.28% | 11.14% | 8045.9 | 34.53% |
| 8,192 | stride5 | 1140.9 | 9.096 | 7.55% | 11.06% | 7311.2 | 27.95% |

NCU captures one complete steady-state VM launch. Under RR at context 128, simulated interval 120 has 169 idle SMs with only the layer-12 beta/decay projection running. Reducing concurrent work on that worker lets linear layers enter recurrent state earlier. Incorporating DAG waiting into worker availability further drops context-128 median state dependency wait from 17.70 to 7.04 µs (separate `eft_bytes` role trace). At context 8,192, RR simulated interval 32 runs only 16 attention partitions for ~200 µs. Simulation models queue load and dependencies; hardware warp roles and dual instruction slots can overlap across tasks.

### Numerics and Replay

| Context (tokens) | Max absolute error | RMSE |
|---:|---:|---:|
| 16 | 0.107981 | 0.023185 |
| 128 | 0.087728 | 0.017102 |
| 1,024 | 0.120462 | 0.022846 |
| 8,192 | 0.106747 | 0.017648 |

Full-vocabulary logits across all four contexts are finite, restored-state replays match identically, and historical KV checks pass. Continuous 8-step decoding from contexts 16 and 8,192 both pass asset reference verification. [Fixed benchmark inputs](../../../baselines/inputs.json) · [HF reference logits](../../../baselines/hf_reference.pt.gz) · [Step-by-step results](../asset/results.json)

### Budget and Samples

`start` is logged as log 0, followed by 29 schedule proposals (30 log entries total). Across these proposals, 111 distinct non-RR FIFOs were measured on all four contexts; repeat measurements, NCU runs, simulations, cost sweeps, and queue edits for the same idea share the proposal ID. All 15 screening and confirmation paired windows held the shared GPU lock with zero external compute PIDs observed; maximum relative range of RR block medians across windows was 0.221% (below the 1.2% screening cap). All contexts share one plan, and gains are reported from same-window pairs. [Full decision log](../log.jsonl) (raw `searchwork/runs/confirmation-refined/` deduplication and screening files were pruned for the public release).

Percentages below show equal-weight screening latency reduction relative to RR for each proposal's listed trial. Values near control jitter do not prove gains on their own. Rows whose parent is a specific trial also record same-round comparisons against that parent in `log.jsonl`.

| Log / Proposal | Listed Trial | Screening Reduction | Parent Plan |
|---|---|---:|---|
| 001-rank | rank_conv8 | +2.42% | start |
| 002-advance-ba | ba_lane0 | +3.46% | start |
| 003-head-locality | head2 | +0.01% | start |
| 004-attention-release | attn_lane2 | +0.21% | start |
| 005-conv-overlap | conv85 | -0.87% | start |
| 006-mlp-overlap | mlp2 | -0.03% | start |
| 007-ready-time | eft_down15 | +3.93% | start |
| 008-state-workers | state4 | -0.41% | start |
| 009-output-width | out160 | -0.01% | start |
| 010-reducer-affinity | reduce40 | +0.19% | start |
| 011-event-release | event_bytes | +3.84% | start |
| 012-regional-fifos | bytes_lin_mlp | +1.61% | start |
| 013-match-fragments | link_linear | +1.22% | 001-rank/bytes |
| 014-slot-prefetch | credit25 | +3.88% | 001-rank/bytes |
| 015-sparse-placement | spread11 | +0.07% | start |
| 016-combine-stages | combo_all | +4.57% | 007-ready-time/eft_bytes |
| 017-trace-transitions | transition50 | +3.79% | 007-ready-time/eft_bytes |
| 018-idle-gap-moves | holesdeep | +2.55% | 001-rank/bytes |
| 019-gate-priority | gate_close | +4.05% | 007-ready-time/eft_bytes |
| 020-head-tail | tail_start | +3.65% | 007-ready-time/eft_bytes |
| 021-cross-layer-ba | handoff_last | +4.56% | 016-combine-stages/combo_all |
| 022-input-mix | mix14 | +4.55% | 016-combine-stages/combo_all |
| 023-kv-producer-affinity | kv_remote | +4.57% | 016-combine-stages/combo_all |
| 024-dense-address-wave | stride5 | +5.38% | 016-combine-stages/combo_all |
| 025-worker-permutation | worker_reverse | +4.59% | 016-combine-stages/combo_all |
| 026-last-arrival-order | last_stagger | +3.03% | 016-combine-stages/combo_all |
| 027-context-regret | ctx_minmax | +4.57% | 016-combine-stages/combo_all |
| 028-measured-phase-tails | donate_many | +4.69% | 016-combine-stages/combo_all |
| 029-profiled-layer-selection | layer3 | +4.56% | 016-combine-stages/combo_all |
