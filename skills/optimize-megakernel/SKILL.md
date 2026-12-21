---
name: optimize-megakernel
description: Select queue schedule, operator implementation, or task DAG changes from decode measurements and re-verify on the target model, hardware, and batch.
---

# Optimize a Decode Megakernel

Load the target DAG, plan, and results from a pre-built hardware asset under `megakernel_models/<model>/hardware/<hardware>/batch<N>/` (or a new backend built on `Megatemplate` for any Hugging Face model supported by `Engine` / `ModelSpec`). Run the benchmark first—using `magos download <model>` (`$HF_HOME`), `--model <path-or-hf-repo-id>`, or `$MAGOS_MODEL_DIR`—to record per-context GPU decode latency and full-vocabulary logit errors. For any published batch (including Qwen3.8-27B), one implementation, DAG, and plan covers all four contexts (16, 128, 1,024, and 8,192 tokens).

Follow the [diagnostic guide](../diagnose-megakernel/SKILL.md) to inspect the parent's wait chains, role intervals, and whole-kernel NCU counters. Under **GOS**, **G** (Task Graph) modifies tasks and dependencies, **O** (Operator) modifies kernel implementations, and **S** (Schedule) modifies worker queues. Cite the exact measurement backing each hypothesis and keep measured values distinct from estimates.

| Observed Bottleneck | GOS Change and Reference | Paired Control |
|---|---|---|
| Ready tasks contend for workers; critical producers sit deep in a FIFO | **S**: hoist or migrate tasks across workers, or search discrete per-opcode / per-layer costs with the two-heap scheduler; [schedule](references/schedule.md) | Fix DAG and operators |
| Scheduled tasks spend time in data movement, page handoff, compute, or stores | **O**: audit per-phase page utilization and operator pipeline; [operator](references/operator.md) | Fix task semantics, dependencies, and FIFO |
| Successor weight tile arrives late, or prefetch crowds out current transfers | **O**: look ahead in the local FIFO and choose [prefetch warp and trigger event](references/operator.md#l2-prefetching-via-instruction-lookahead) from role traces | Fix DAG, FIFO, target tile, and bytes; vary issuer role or trigger separately |
| Completed input blocks sit unused during low-bandwidth dips, or few long tasks dominate the tail | **G**: check tile publication vs. first use in role traces and trace blockers along DAG edges; [DAG](references/dag.md) | Build an RR plan for the new graph and compare against the full prior implementation |

Use NSYS to isolate the steady-state launch, NCU for device counters, and role traces to pin stalls to exact producers and FIFO slots. [Decode diagnosis guide](../diagnose-megakernel/SKILL.md)

State every hypothesis as an observable prediction—for example, "releasing weight pages earlier shortens the next loader's first-page wait."

Verify finite logits, cosine similarity, max absolute error, and RMSE on every candidate. With tracing disabled, alternate candidate and control under identical state restoration, warmup, and timing boundaries. Record per-context median latency and spread, using the asset's payload bytes and nominal bandwidth for logical MBU.

## One Work Log Entry per Proposal

Each target shares one `searchwork/log.jsonl`. Log every concrete candidate proposal, including failed or reverted ones. Code reading, analysis, baseline reproduction, profiling, and repeat timing are evidence and do not create new entries. Reuse one `id` across updates as measurements and interpretation are filled in.

| `type` | GOS Axis and Scope of One Entry |
|---|---|
| `operator` | **O**: implementation change with fixed DAG and FIFO—pipelining, paging adaptation, page size, physical layout, or release order. |
| `graph` | **G**: change to task tiling, splitting, fusion, or producer-consumer edges (`magos log --type graph`). Regenerate tasks, edges, and per-task nominal GMEM bytes, and build an RR baseline with the new task IDs. The new DAG, its RR plan, and minimal operator adaptation required to run it count as one entry. |
| `schedule` | **S**: worker assignment or FIFO order change with fixed DAG and operators. One discrete cost search around a single idea—regardless of opcodes, layers, levels, refinements, or re-runs—is one entry. Iterative manual moves/swaps for one scheduling idea are also one entry; open a new ID for a distinct scheduling idea. |

Starting from RR, executing all three steps below produces **3 log entries** with distinct IDs:

| Order | `type` | Baseline and Scope |
|---|---|---|
| 1 | `schedule` | First transition from original-graph RR to two-heap critical-path scheduling, typically starting at unit cost 1. Measure directly, search discrete costs, or hand-tune the FIFO under one ID. Log the transition even if the resulting FIFO matches RR, noting the identity. |
| 2 | `graph` | After splitting or changing tasks, run and benchmark the new graph's RR plan first. Building that RR plan is part of the `graph` entry. |
| 3 | `schedule` | Once the new graph runs, use entry 2's RR plan as `parent`, fix the new DAG and operators, rebase prior costs by nominal GMEM byte ratios, and generate two-heap candidates. Any discrete search or manual plan edits belong to this single new ID. |

Entry 3's `parent` points to entry 2 (the new graph's RR baseline). If a round stops at the new graph's RR, log only what was actually executed.

A new entry requires only `id`, `type`, and a one-sentence `idea`. Tag the baseline with `parent` and update changed fields by `id` as results arrive. Attach trace paths, commands, measurements, and failure reasons. Log CPU-rejected cyclic queues directly without fabricating GPU timings.

- **Performance**: record `baseline_gpu_decode_us` and `candidate_gpu_decode_us` as uninstrumented medians under matching timing boundaries, plus `samples_us` or report paths for spread. Record logical `mbu` as a 0–1 ratio matching the asset definition. List real-generation TTFT/TPOT separately with units if measured.
- **Correctness**: under `logits`, state `reference` and record `finite`, `cosine`, `max_abs`, `rmse`, and `top1_match` (worst-case values and `matched/total` across batched requests). Add multi-step replay checks whenever cross-step state is touched.
- **Diagnosis and conclusion**: point `profile` to candidate traces or Nsight reports with explicit values, units, windows, and task IDs. Keep measured DRAM bandwidth, byte-estimated latency, and logical MBU distinct. Record `status`, `interpretation`, and `next_experiment`; leave unmeasured metrics blank and cite exact failure locations and evidence.

**Archiving candidates.** Keep recoverable candidate files under `searchwork/code/` at repo-relative paths (shared edits, backend code, config, DAG + compressed payload, plan, and generator scripts). Sync edits there before logging. Keep weights, caches, and profile dumps outside `searchwork/code/`. Put commands, candidates, and raw runs under `searchwork/runs/` (optionally grouped by proposal ID), and write detailed analyses under sibling `analysis/`.

Example: logging a queue swap and CPU validation failure in a standalone work directory:

```bash
magos log --searchwork "$searchwork" --id advance-producer --type schedule \
  --parent published --idea "Hoist DOWN 9192 one slot to inspect LM Head 9218 wait"
magos log --searchwork "$searchwork" --id advance-producer \
  --status rejected --note "9028 is a direct predecessor of 9192; swap creates a DAG+FIFO cycle"
```

Pass `--asset "$asset"` to target the asset's `searchwork/` directly, or `--proposal FILE` to load a JSON object such as `{"id":"trial-1","measurements":[{"context":128,"candidate_gpu_decode_us":990}]}`. Fields replace wholesale (keep the full `measurements` list when adding contexts), and explicit CLI flags take precedence.

On every 5th new proposal (`5, 10, 15, ...`), the logger archives `code/` into `snapshots/00005.tar.gz` and records the archive path on that line (skipping the tarball if `code/` is empty). Failed proposals count toward the sequence; follow-up updates keep the original index and snapshot. Update published assets only after independent re-measurement confirms the gain.
