---
name: build-megakernel
description: Implement or extend a CuTe decode megakernel, design global instructions, cross-SM dependencies, slots, and page handoff, and wire its DAG and worker queues into the MAGOS agent.
---

# Build a Decode Megakernel

MAGOS builds on three core pillars: `Megatemplate` (persistent CTA runtime and protocols), `agent` (traces, DAG validation, scheduling, and work logging), and `skills` (repeatable build/diagnose/optimize workflows). Select the target model, hardware, and batch (or create a new hardware backend for any Hugging Face model supported by `ModelSpec`). Keep shared model dimensions in `ModelSpec` / `config.py`, and place opcodes, tile shapes, buffer layouts, and release granularities in the hardware backend. `Megatemplate` handles instruction fetch, slot lifecycle, and shared-page handoff. [Template entry point](../../Megatemplate/README.md)

The codebase targets CuTe DSL 4.8.0 (minimum 4.6.2). Emit inline PTX directly with `cute.arch.inline_ptx`; both FP32 constants and runtime values can be passed via `read_only_args`. Implement per-target arithmetic and reductions under `ops/`, and keep primitives shared across batches under the model's `hardware/` directory. After porting, inspect generated PTX for redundant loads or recomputation—especially zero-initialized first-round MMA accumulators and reciprocals inside loops.

## Hugging Face Integration

[Engine](../../megakernel_models/engine.py) and `ModelSpec` work with arbitrary Hugging Face models—resolving any HF Hub repo ID, `$HF_HOME` cache entry from `magos download <model>`, `$MAGOS_MODEL_DIR` directory, or local checkpoint path (`--model <path-or-hf-repo-id>`)—to load safetensors, manage requests, and run native HF prefill and generation. Published targets under `megakernel_models/` are pre-built hardware assets that validate architectural compatibility against `ModelSpec`. Bind an existing HF model with `Asset(path).attach(model, tokenizer)`. New backends integrate through `MegakernelEngine.from_hf`, reusing the per-request view from [buffers.py](../../megakernel_models/buffers.py). Operators own physical strides, weight mappings, and hybrid attention state conversion. Load published test cases via `Asset(path).inputs(context)` and feed the fixed decode tokens row by row during verification.

## Instruction Fetch and Execution

Each persistent CTA drains one global instruction FIFO. Configure instruction width, warp roles, and storage geometry via `instruction.VMConfig`, and pass queues and timing tensors via `runtime.VMGlobals`. Word 0 is the `int32` opcode (`0` is reserved for padding NOP); remaining words are backend-defined. The default configuration uses two instruction slots so the controller can prepare the next instruction while workers execute the current one. Wait for all worker warps to finish before reusing a slot. [Instruction encoding](../../Megatemplate/instruction.py) · [VM runtime](../../Megatemplate/runtime.py)

The default five-role split is controller, dependent loader, nondependent loader, consumer, and storer. For custom warp partitioning, implement `ops.worker(ctx, model)`: the last warp fetches instructions and the remaining warps dispatch on `ctx.warp`. Backends may specify each FIFO's active prefix via `queue_length`; every role must observe the same length.

## Cross-SM Dependencies

Allocate global barrier counters by data region and version. Once a producer finishes writing and synchronizes all writing threads, the publishing thread calls `signal_add`. Consumers call `wait_ge` for the required version and synchronize readiness with all reader threads. Asynchronous copies must issue the matching proxy fence on the producer side. Use `arrive_last` to elect the final contributor responsible for publishing a reduction. Whenever a queue spins across CTAs, guarantee that all producers can co-reside and never reuse a counter before the prior step completes. [Synchronization primitives](../../Megatemplate/sync.py) · [Copy and visibility](../../Megatemplate/copy.py)

Backends can write custom wait/signal logic or reuse `instruction.Wait`, `Signal`, and `header`. With the standard header, encoding, DAG projection, and device decoding must all share the same `wait_slots`.

## Shared Pages and Slot-Private Storage

- **Page geometry** is backend-chosen. Pass a positive byte size `page_bytes` to `VMConfig.for_hardware`, with either an explicit `num_pages` or automatic sizing from the SMEM budget. Check vector and DMA alignment against physical stride, in-page offset, and access width. Measure per-phase [shared-page utilization](../optimize-megakernel/references/operator.md#shared-page-payload-and-turnover).
- **Page handoff** spans slots. Call `ctx.wait_page(lid)` before use and `ctx.finish_page(lid, count)` after the final access or async transfer completes. Every physical page must accumulate exactly `cfg.page_arrivals` arrivals per generation, including unused pages. Express the predecessor's release order with `release_lid` and prioritize early consumers in the successor with `acquire_rank`. Use `fixed_page_id` when a pinned slot is required, verifying the final physical mapping is complete and duplicate-free.
- **Slot-private scratch** is optional. Setting `scratch_bytes=0` omits the member; passing an integer or opcode-to-bytes map allocates the maximum size per slot, accessed via `ctx.scratch_ptr(dtype)`. Reserve dynamic mbarriers via `max_dynamic_semaphores`; the initializer returns the initialized prefix length so the controller invalidates exactly those entries on reuse. [Device layout and page API](../../Megatemplate/pages.py)

With fixed physical page IDs, set `remap_pages=False` to drop the per-slot page ID table and omit page-mapping callbacks. Use `ops.prepare_slot(ctx, model)` for controller work between fetch and publish, and `ops.fetch_width(instructions, width)` to customize fetch width.

Both H100 and RTX 5090 support 1-D bulk transfers and 4-D tensor maps in [copy.py](../../Megatemplate/copy.py); choose based on operator layout. SM89 copy groups and barrier differences live under [arch](../../Megatemplate/arch/).

## Lookahead, Tracing, and Agent Integration

Read successor operands from `ctx.instructions[ctx.worker, q, word]` within the active queue range, compute addresses, and issue L2 hints with `prefetch_l2`. Five-role VMs can override `prefetch_window` on a `MegakernelVM` subclass and select the issuing role with `VMConfig.prefetch_role` (default: nondependent loader, right before waiting on the current slot). Hold the FIFO constant while comparing issuing warp, trigger event, and lookahead distance against first-use latency and step time. For phase-specific hints, issue inside the role callback; see [L2 prefetching via instruction lookahead](../optimize-megakernel/references/operator.md#l2-prefetching-via-instruction-lookahead).

Wrap the entire dependency wait with `ctx.record(tm.T_DEP_WAIT, 0)` and `ctx.record(tm.T_DEP_WAIT, 1)`, and mark publication with `ctx.record(tm.T_SIGNAL)`. Standard `wait_header` and `signal_tile` already emit these markers. Multi-stage publications must distinguish output versions rather than attributing the final timestamp to all successors. Record page IDs or custom metadata with `ctx.record_value`. Always disable timing when measuring decode latency. [Timing schema](../../Megatemplate/timing_schema.py) · [CuTe compilation details](references/cute.md)

Construct graphs from `Wait` and `Signal` records via `build_collective_graph`; last-arriver outputs depend on all contributors. For custom protocols, pass `(parent, child)` edges to `Graph.from_edges(tasks, edges)` or predecessor lists to `Graph(tasks, parents)` (identical parent sets are shared automatically).

When no DAG snapshot exists on disk, the agent calls the backend's `dag.build_graph()` or `dag.build_graph(dims)`. Keep DAG snapshots and plans in sync after graph edits. Set `task.group = (layer, opcode)` for per-layer cost overrides, and implement `cost.byte_counts(graph, context)` to return nominal GMEM bytes per task ID. The hardware directory's `benchmark.plan_evaluator(asset, model_path, cfg)` supplies the live FIFO evaluator.

After any task split change, generate a baseline with `round_robin(graph, workers)` and log a `graph` entry alongside the new DAG. For subsequent `rank_plan` or manual FIFOs, check coverage and cycles on CPU with `validate(graph, queues)` (or `magos schedule --asset "$asset" --plan "$plan" --check-only`) and encode via `instruction.tensorize(..., instruction_words=cfg.instruction_words)`. Verify CPU invariants with `pytest -m "not gpu"`, then inspect predecessor release and cross-slot overlap with traces. [Graph and cost rebasing](../optimize-megakernel/references/dag.md) · [Queue scheduling](../optimize-megakernel/references/schedule.md)

Connect the plan to the [diagnostic loop](../diagnose-megakernel/SKILL.md) with `magos trace --asset "$asset" --profile "$run/trace"`. Validate one plan across all supported contexts—checking full-vocabulary logit finiteness, cosine similarity, max absolute error, and RMSE—and verify multi-step state replay whenever page reuse, barriers, or state writebacks change.
