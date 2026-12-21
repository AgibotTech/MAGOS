# Megakernel Queue Scheduling

**With DAG, operators, and worker count fixed, the agent directly chooses which worker executes each task and its position in that worker's FIFO.** Start from the asset plan, a two-heap generated plan, or a hand-built queue. One candidate plan is shared across all contexts of the target.

The first transition from original-graph RR to two-heap scheduling normally benchmarks `magos schedule --asset "$asset" --cost-model unit` against the asset's original-graph RR plan. Post-split scheduling compares against the new graph's RR plan, starting from byte-rebased prior costs. Each scheduling phase is logged as one `schedule` entry, separated by one `graph` entry covering the new DAG and its RR baseline. Measuring the initial candidate, running a discrete cost search, or hand-editing FIFOs for the same idea all stay under the same proposal ID. [Work log accounting](../SKILL.md#one-work-log-entry-per-proposal)

## Edit Plans Directly from Trace Observations

Read the baseline `trace.dag` and whole-kernel NCU report first. Use `--task ID` to walk wait chains back to the blocking producer. If `inputs_ready_before_dispatch_us` is positive, inspect preceding entries in that worker's FIFO, slot reclamation, and controller dispatch time. That delta includes control overhead and is not purely eliminable queue delay; prefetching, double slots, and parallel warps overlap adjacent tasks. [Diagnostic guide](../../diagnose-megakernel/SKILL.md) · [Dependency analysis](dag.md)

When a ready producer delays multiple consumers, hoist it earlier in its FIFO or migrate it to a worker with an earlier gap. When latency concentrates in first-use waits or memory contention, change instruction adjacency to see whether lookahead prefetch covers transfers or staggering large reads reduces contention. Always inspect displaced tasks and their successors to verify where the step's long tail moves.

Save candidate queues as JSON with a `queues` list (one task-ID sequence per worker in execution order) or as a bare 2-D list. Validate cycles on CPU before running on GPU, or call `agent.dag.validate(graph, queues)` in Python.

```bash
magos schedule --asset "$asset" --plan "$plan" --check-only
magos trace --asset "$asset" --plan "$plan" --profile "$run/trace"
magos schedule --asset "$asset" --plan "$plan"
```

The first command verifies that every task appears once and that the union of DAG edges and FIFO adjacency edges is acyclic; errors report a concrete predecessor-to-successor cycle with worker ID and 0-based queue index on FIFO edges. Resolve cycles while preserving true data dependencies. This checks input-graph and FIFO ordering only—device staged publications, barrier counts, and page release order still must match the kernel. The second command inspects release and wait shifts on the candidate's own trace. The third benchmarks the asset baseline and manual candidate on targets with a live evaluator (optionally adding `--cost-model` to compare automated candidates).

## Discrete per-Opcode Cost Tables

Choose the opcodes, layers, and multiplier levels to test. Save a cost table as JSON so generation, estimation, and live search read the exact same file:

```json
{"base":"bytes","global":{"3":[0.5,1,2]},"layers":{"7":{"3":1.5}}}
```

- `global` sets per-opcode multipliers (default `1`). `layers` overrides specific opcodes by layer index from `task.group = (layer, opcode)`. Above, layer 7 opcode 3 stays fixed at `1.5`, while opcode 3 in all other layers sweeps three values. Scalars stay fixed; lists expand into discrete combinations. Pass multiple files to compare coupled parameter bundles.
- `base: "unit"` uses multipliers directly as task costs (pure `unit` assigns cost `1` to every task). For post-split schedules, `base: "bytes"` rebases costs by nominal traffic: letting `B(t)` be the equal-weighted mean nominal GMEM read+write bytes of task `t` across target contexts, cost is `k[layer, opcode] × B(t)`. Zero-byte tasks receive weight `0` under this model.
- After changing tiling or splitting, keep comparable per-byte multipliers and recompute `B(t)` from the new backend. If the prior table stored absolute cost `C`, calibrate against that opcode's old mean bytes `B` (using the layer-specific mean for layer overrides): for `B > 0`, new cost is `C × B_new / B`. If old reference bytes are all zero, fall back to the global multiplier, then `1`. Re-reads, writebacks, and tail tiles reflect their new byte counts, and uncalibrated new opcodes default to `1`. To price pure-control tasks explicitly, pass per-task weights to `rank_plan(graph, workers, costs)`. [Cost API](../../../agent/cost.py)

The two-heap scheduler first computes longest weighted path to exit in reverse topological order. The ready heap pops the highest-rank task (ties broken by lowest task ID), and the load heap appends it to the worker with lowest accumulated cost (ties broken by lowest worker ID). Double slots, warp roles, nondependent prefetching, and memory contention all shift real execution time relative to static cost; compare cost tables or edit plans directly on the same DAG. [Scheduler implementation](../../../agent/schedule.py)

## RR Equivalence and Prefix Invariance on Layered DAGs

Here "stage" means a topological stage (one transformer layer can span multiple stages). Under these sufficient conditions—same graph, empty initial queues, task IDs strictly increasing by stage, edges only between consecutive stages, every non-first task having a predecessor, every non-last task having a successor, and uniform positive weights within each stage (partial cross-stage connectivity is fine):

1. **With unit cost 1 everywhere, two-heap FIFOs match `agent.dag.round_robin` exactly.** Every task in a stage shares the same rank (remaining stage count), so tasks pop by stage and then task ID, and uniform cost cycles the load heap across worker IDs. Arbitrary branching DAGs with early-ending paths can give a higher-ID root a larger rank and diverge from RR.
2. **Changing only suffix-stage weights leaves every worker's prefix FIFO identical**, provided stage-internal weights remain uniform and positive before and after. Suffix changes add a constant offset to prefix ranks without changing pop order, and unchanged prefix costs yield identical load-heap assignments. Changing only a subset of tiles or opcodes inside a suffix stage can promote branches feeding them and requires regenerating from scratch.

To verify in practice, generate both plans on the same DAG and worker count and compare each worker's leading sequence up to the cut point (matching task identities after graph edits). Identical static prefixes do not guarantee identical prefix runtimes, because lookahead prefetch and cross-SM bandwidth contention from suffix tasks can still affect prefix latency.

## Byte Estimation, Live Search, and Archiving

Pass `--generate FILE` to emit queues without benchmarking (RR by default, or two-heap with `--cost-model unit`, `bytes`, or a single JSON cost file). Build RR with new task IDs after graph edits, or reproduce a published recipe with `--rebuild FILE`.

```bash
magos schedule --asset "$asset" --estimate "$ctx" --cost-model bytes unit "$model_json"
magos schedule --asset "$asset" --cost-model bytes unit "$model_json"
```

`--estimate` scores unmeasured queues using per-task nominal bytes at the chosen context for fast pre-screening. Live search benchmarks the asset plan first, deduplicates identical complete FIFOs, and evaluates one shared plan across all contexts. Each run writes cost tables and timings to `trials.jsonl` and saves the lowest-scoring candidate to `best_plan.json` and `best_measurements.json`. Custom evaluators can call `run_search(graph, initial, byte_costs, models, evaluate, output)`, returning a finite positive `score` (lower is better). Log all searches and manual edits for one idea under a single `schedule` entry, disable tracing, and independently re-verify per-context latency, spread, and full-vocabulary logits. [Logging and snapshots](../SKILL.md)
