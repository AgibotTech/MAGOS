# Megakernel Task Partitioning and DAG Design

**A task tile is the independently enqueueable unit of work executed by one worker CTA.** A backend controls which requests, output rows, heads, history token ranges, or reduction slices each global instruction covers, and may also wait and publish in multiple stages within one instruction. Task granularity, global-barrier publication regions, and shared-memory copy/compute tiles can all be designed independently. Before editing a DAG, write down the exact input region and version needed for the successor's **first compute tile**, then decide where standalone tasks or finer release points pay off.

## Start from Low-Bandwidth Windows or Wait Chains

Use NSYS to pick a steady-state decode launch and separate in-kernel execution from inter-launch gaps on the same stream. Whole-kernel NCU DRAM read/write bytes and duration give mean bandwidth; PM sampling pinpoints bandwidth drops. To check whether a dip reflects a shortage of runnable tiles, inspect producer publication, successor dependency readiness, and first use in a same-launch aligned role trace. Independent captures can compare phase behavior, but per-task time correlation requires a shared clock basis. [Trace inputs and clock alignment](../../../agent/README.md#trace)

Check whether the downstream's first tile already has all required inputs before the entire upstream finishes. If downstream waits on an overly coarse counter, narrow publication and wait granularity. If it is already ready behind other instructions, try FIFO scheduling first. If it has started but stalls on pages or transfers, inspect the operator pipeline. [Schedule](schedule.md) · [Operator](operator.md)

## Design Task Tiles from Read/Write Relations

For each candidate tile, list the data regions and versions it reads, the outputs it writes, and its earliest consumer. Partition along axes that break critical waits—tensor dimensions, requests, state ownership, or producer-consumer stage boundaries.

| Bottleneck | Graph Change | Cost to Verify |
|---|---|---|
| Few long tasks available to dispatch | Split tiles across independent outputs, requests, or disjoint state regions so multiple workers write concurrently | Whether tiles re-read shared inputs and whether tail tiles amortize fetch and sync overhead |
| Downstream needs only a slice yet waits on the whole upstream | Publish in segments matching downstream's first-use slice, listing all writers per segment; enqueue separate successors or pipeline staged waits inside one instruction | Separate tasks balance across workers; staged instructions reuse pages and accumulators; check extra counters, page lifetimes, and actual first-use timestamps |
| Single output's reduction chain is too long | Split along an associative reduction axis so tasks emit partials and one final publisher merges them | Merge math, accumulation precision, partial read/write traffic, and last-contributor completion time |
| Intermediates spill to GMEM and re-read frequently | Fuse adjacent stages or fold small ops into the consumer while preserving release points needed by other readers | Net traffic savings vs. delaying sibling consumers or duplicating compute |

Publication scope and task size are orthogonal. When one instruction consumes staged inputs, the task-level DAG must include every true producer for the whole instruction, and the kernel must acquire each stage's barrier before first access. Reaching a shared counter threshold proves only that *that many* contributors arrived; consuming a specific slice requires verifying every writer for that slice has published.

### Two Common Patterns

- **Chained projections** can split along the input channel dimension `I`. Computing `W[R, I] × x[I]` waits only on producers of channel slice `I` while upstream generates the remaining channels. Reduce chunk partials for output row block `R` before publishing the final result, adding the residual once. Shrinking only output row blocks `R` increases task count while still requiring every input channel, often leaving first-read time unchanged.
- **Attention** maps naturally to `(request, KV group, history split)`. The KV group controls **who waits on whom**: once Q, K/V, and auxiliary inputs for one query-head group are ready, attention overlaps with projections for other groups. The history split controls **in-group parallelism**: workers scan disjoint valid token slices, then stably merge per-slice maxima, normalizers, and weighted value accumulators per request and query head. Vary these two axes independently, inspect first-group start and final-merge completion, and verify tail slices, empty slices, and current-step K/V write ownership.

## Walk Back Wait Chains Along DAG Edges

With matching DAG, FIFO, and role trace, inspect `trace.dag` per the [diagnostic guide](../../diagnose-megakernel/SKILL.md). Start with `blockers` to find publishers delaying multiple waiters. `waiter_us` sums each waiter's overlap between wait and publication inside the window, so concurrent waiters accumulate; verify impact on downstream reductions and final output before assuming step-time savings.

Pass `--task ID` for a specific consumer and inspect `chain` to compare wait start, predecessor publications, and observed readiness. Attribution recurses only when every predecessor has a timestamp and a unique latest publisher falls inside the wait window. When staged publication, ties, or missing timestamps stop attribution, inspect the exact barrier counter, data region, and role events; storer exit time is not a substitute for publication.

If the blocking producer already had its inputs, inspect prior FIFO entries and slot handoff. If it was already dispatched, inspect the gap between wait readiness, copy, and first use. If the wait region exceeds what the first tile actually needs, change graph partitioning or release granularity. [Schedule](schedule.md) · [Operator](operator.md)

## Validate Hypotheses with a New Graph

Update task generation, per-task nominal GMEM byte estimation, and kernel wait/signal protocols together. Audit every read region's writers, data versions, arrival counts, and cross-SM visibility—including tail tiles, empty partitions (if any), and cross-step counter reuse. Recompute per-task nominal GMEM bytes across all contexts, build a round-robin baseline using the new task IDs, and pass it explicitly to the backend. Verify every task appears exactly once and the combined DAG + FIFO graph is acyclic. Log the new graph, RR plan, and minimal operator adaptation as one `graph` entry. Because task IDs may shift, match old and new tasks by output region and producer-consumer role.

```python
from agent.dag import round_robin, save_plan, validate

rr = round_robin(new_graph, workers)
validate(new_graph, rr)
save_plan(rr_path, rr, method="round_robin")
```

After benchmarking the new graph's RR plan, open a `schedule` entry with that RR entry as `parent`. Inspect its role trace and NCU report. Starting from the pre-split `old_model`, compute `old_bytes` and `new_bytes` (via `mean_task_bytes`) across the same contexts; align opcode IDs semantically if opcodes changed. Record the rebased `model` in the new schedule entry's `cost_spec`; measuring it directly, searching discrete costs, or editing queues manually all stay under this one schedule ID. [Cost rebasing and FIFO comparison](schedule.md)

```python
from agent.cost import rebase_cost_model, task_costs
from agent.schedule import rank_plan

model = rebase_cost_model(old_graph, old_bytes, old_model, new_graph)
queues = rank_plan(new_graph, workers, task_costs(new_graph, new_bytes, model))
save_plan(candidate_path, queues, method="rank", cost_spec=model)
```

Benchmark at least the context that exposed the bottleneck. Compare upstream first publication, downstream first-tile start, final merge completion, and step end to verify waits did not simply migrate into the merge. For low-bandwidth dips, check both window width and total DRAM bytes so extra partial traffic does not masquerade as speedup. Validate finite logits, cosine similarity, max absolute error, RMSE, and cross-step state. Finally, disable tracing and run paired timings across all contexts using one unified plan against the full previous implementation; update published assets only after independent re-measurement confirms the gain.
