# GOS Optimization Tools

Run `magos --help` or `python -m agent --help` from the repository root. The `agent` package provides three standalone tools for **GOS** (task **G**raph, **O**perator, **S**chedule) diagnosis and search: `trace`, `schedule`, and `log`.

```bash
asset=megakernel_models/llama32_1b/hardware/h100/batch1
run="$asset/searchwork/runs/baseline"
magos schedule --asset "$asset" --check-only
```

## Trace

Capture timing events at a target decode state with `words, times = engine.profile()`, then save the run with `agent.trace.save_trace(run_dir, words, times, fifos, ctx)` using the executed task-ID queues. The examples below assume `run_dir` is `$run/trace`.

```bash
magos trace --asset "$asset" --profile "$run/trace/timing.pt" --task 9218
magos trace --asset "$asset" --profile "$run/trace" --window 800 825 --out "$run/waits.json"
```

Terminal output reports trace coverage, the attributed wait chain, top cumulative blockers, and the longest intervals per role. Pass `--out -` to emit full JSON to stdout, `--plan FILE` to inspect an alternate FIFO plan, and `--context N` to verify or backfill context length. The tool checks FIFO, position, opcode, and context consistency.

| JSON Field | Meaning |
|---|---|
| `trace.dag.chain` | Walks backward from a waiting task via observed signal releases. When `--task` is omitted, starts from a waiter blocked by the highest-impact producer. Chains may extend outside `--window`. |
| `trace.dag.attribution` | Continues only when all predecessors are observed and a unique latest release falls inside the wait interval. Stops on missing samples, ties, early releases, or post-ready releases. |
| `trace.dag.blockers` | Top eight blocking producers. `waiter_us` sums each waiter's overlap with `--window` before release (parallel waiters add independently). `inputs_ready_before_dispatch_us` highlights FIFO/slot handoff slack. |
| `trace.longest_observed_role_intervals`, `trace.longest_observed_page_waits` | Top five intervals per phase overlapping `--window` (the role table also keeps `--task`). Page waits inspect the previous user of the same physical page on the same worker. |

`timing.pt` stores instruction words, timestamps, FIFOs, context, and publish-field offsets, and is read first when present. Legacy captures may supply `instructions.csv[.gz]` (`instruction_id,worker,queue_index,opcode,dep_wait_begin_us,dep_ready_us,signal_publish_us` plus [role fields](trace.py)) and optional `pages.csv[.gz]` (`instruction_id,role,physical_page,logical_page,wait_begin_us,ready_us,release_end_us`), leaving unobserved cells blank.

### Optional PM Alignment

```bash
magos trace --asset "$asset" --profile "$run/trace" \
  --pm "$run/pm.ncu-rep" --action 0 --out "$run/aligned.json"
```

Both PM counters and `timing.pt` must come from the **same instrumented launch**. `--action` (0-indexed) may be omitted if the report contains a single action; JSON exports with an `actions` array are also accepted. Single-pass collection is required, and dropped samples are rejected. Clock-offset bounds are estimated from hardware and CTA span; CSV traces must supply `origin_globaltimer_ns` and `span_us` in `metadata.json`.

`trace.pm` reports the sample table, minimum-bandwidth sample, and clock uncertainty. Samples extending past CTA boundaries remain in the table but are excluded from minimum ranking. By default, analysis targets the support window of the lowest sample; `--window` overrides the software window and selects the lowest sample within it. Device-wide PM samples cannot attribute bandwidth to an individual task—use Nsight Compute and Nsight Systems directly for whole-kernel analysis ([diagnose-megakernel](../skills/diagnose-megakernel/SKILL.md)).

## Schedule

```bash
# CPU-only operations
magos schedule --asset "$asset" --rebuild build/rebuilt.json
magos schedule --asset "$asset" --generate build/rr.json
magos schedule --asset "$asset" --generate build/rank.json --cost-model unit
magos schedule --asset "$asset" --plan build/rank.json --check-only
magos schedule --asset "$asset" --estimate 8192 --cost-model unit bytes

# On-GPU evaluation
magos schedule --asset "$asset" --plan build/rank.json --cost-model bytes
```

- `--rebuild` reconstructs the published plan from the asset recipe. `--generate` produces round-robin (RR) by default, or a two-heap backward critical-path schedule when given a single cost model. Both work on newly generated DAGs without an existing plan.
- `--check-only` validates task coverage and checks for cycles in the combined DAG + FIFO graph using the asset's worker count. The same validation runs automatically before measuring manual candidates.
- `--estimate` predicts cost from nominal GMEM bytes, device bandwidth, and weighted critical path at a chosen context. Adjacent FIFO edges are modeled serially (real prefetch and double slots can overlap).
- GPU measurements run the asset baseline first, deduplicate by exact FIFO sequence, and write `trials.jsonl`, `best_plan.json`, and `best_measurements.json` under `searchwork/runs/` or `--output`. See [schedule reference](../skills/optimize-megakernel/references/schedule.md).

Construct task graphs via `Graph.from_edges(tasks, edges)` or `Graph(tasks, parents)` (identical parent sets are shared automatically). Loaders prefer `dag.json` or `dag.json.xz` and fall back to the backend's graph builder when absent. When task decomposition changes, regenerate both the DAG and nominal bytes, then rebuild worker queues for the new task IDs.

## Log

```bash
magos log --asset "$asset" --id down-9192 --type schedule --idea "Move task 9192 one slot earlier"
magos log --asset "$asset" --id down-9192 --status rejected --note "9028 is a direct predecessor; swap introduces a cycle"
```

Each ID maps to one record in `searchwork/log.jsonl`. Creating an ID requires only `--type` and `--idea`; updates pass only changed fields. Use `--searchwork DIR` for an alternate directory and `--proposal FILE` to import structured JSON with measurements. Candidate code in `searchwork/code/` is snapshotted every five new IDs ([optimize-megakernel](../skills/optimize-megakernel/SKILL.md)).
