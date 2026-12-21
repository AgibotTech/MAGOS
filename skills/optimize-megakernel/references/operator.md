# Megakernel Operator Tuning

Keep the DAG, FIFO, and input state fixed. Start from the baseline role trace and whole-kernel NCU report. When NCU flags bank conflicts, register spills, or issue stalls, drill into the hot instructions of the affected operator. Pick the steady-state decode launch in NSYS, then use the role trace to see who waits on whom in critical tasks: controller dispatch, nondependent/dependent loader transfer start, consumer first use, and storer publication. Prioritize intervals that delay downstream tasks. Because multiple opcodes and roles share one persistent launch, whole-kernel NCU totals reflect aggregate behavior; anchor hypotheses to sampled PCs, SASS, or role timelines. [Steady-state capture and task localization](../../diagnose-megakernel/SKILL.md)

## Read Hotspots with KDA and NCU

After initializing the KDA submodule (`git submodule update --init --recursive -- third_party/kda`), use KDA's `analyze_reports.py` to compare baseline and candidate `.ncu-rep` captures side by side. To localize stalls, compile with line info, collect `SourceCounters`, and map PC samples to source lines with `extract_stall_hotspots.py`. Consult KernelWiki for architecture-specific memory, sync, and instruction rules (`third_party/kda/skills/ncu-report-skill/helpers/README.md` and `third_party/kda/skills/KernelWiki/index.md`). Check available metrics with `ncu --query-metrics`, and compare captures taken with matching collection and replay settings.

Start with Scheduler Statistics (eligible warps and actual issue rate per scheduler). Where issue drops, check Warp State Statistics for dominant stall reasons. A stall share can rise simply because another wait shrank; evaluate hot PCs, affected role durations, and end-to-end decode latency together.

| NCU Signal | What to Check in the Operator |
|---|---|
| Long Scoreboard / Short Scoreboard | Trace from the waiting SASS instruction back to its producer—L1TEX global/local loads for Long Scoreboard, MIO/shared paths for Short Scoreboard. Weigh transferred bytes, shared conflicts, and first-use distance before changing layout or adding independent work. |
| Barrier / Membar | Identify the last-arriving role at the barrier and inspect producer completion, publication, and consumer first use separately. Polling a readiness flag can also appear on load or branch PCs. |
| LG Throttle / MIO Throttle / Math Pipe Throttle | Inspect issued instruction types, issue density, and target pipe utilization at the hot PC, then test coalescing narrow accesses, spacing issues, or interleaving independent instructions. |

## Check Coalescing, Bank Conflicts, and Spills

- **Global memory**: for a warp load or store, list active lanes, addresses, and access widths, and count distinct 32 B sectors touched. Check whether adjacent lanes are contiguous and whether base alignment, row stride, or tail masks inflate sectors. On the standard LSU path, compare Memory Workload Analysis `Sectors/Req` against the ideal sector count for that access pattern, then check L2 sectors, DRAM read/write bytes, and critical-interval duration to separate request overhead from off-chip traffic. For TMA or specialized paths, read the path-specific counters. [NCU memory chart definitions](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-chart)
- **Shared memory**: inspect `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` and the matching `op_st.sum`. Compare actual vs. ideal wavefronts at hot instructions, trace lane-to-bank mapping per transaction, and account for same-address broadcast reads and wide accesses that inherently require multiple transactions. Test pitch, padding, or swizzle changes while keeping loader store, consumer load, and storer layouts mutually consistent.
- **Registers and spills**: check compiler register counts and spill load/store reports alongside SASS local accesses and NCU local load/store sectors (thread-private arrays also emit local traffic). Once spills are confirmed at hotspots, test shortening live ranges, tuning unroll factors, or changing staging. On architectures with skewed per-role register demand, test PTX `setmaxnreg`: low-demand warpgroups release registers before high-demand warpgroups acquire them. Every warp in a warpgroup must execute uniformly with explicit sync between transitions; acquire stalls if the pool is short. Re-check spills, waits, and issue rates on both sides. [PTX `setmaxnreg`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg)

## Shared Page Payload and Turnover

For each pipeline phase, measure the live, deduplicated payload bytes `u[i]` on each physical page `i`. Padding consumes capacity without counting as payload, and sequential reuses of the same page are evaluated in separate phases. Let page size be `B`, total pages `N`, and pages with nonzero payload `K`:

- Per-page utilization: `u[i] / B`.
- Pool utilization: `sum(u) / (N * B)` (empty pages stay in the denominator).
- Used-page fill rate: `sum(u) / (K * B)` (undefined when `K = 0`).

Low used-page fill rate points to holes, alignment waste, or fragmentation. High used-page fill rate paired with low pool utilization warrants a trace check separating pages still held by the predecessor from pages reserved for the next stage.

When shrinking, packing, or releasing pages early, trace every handoff along `acquire -> transfer complete -> final use -> release` across adjacent instructions and barrier generations, including final iterations and tail tiles. Compare page wait time, overlap transfer volume, and bank conflicts.

## L2 Prefetching via Instruction Lookahead

Scan ahead in the current worker's active FIFO, skipping NOPs, for weight tiles with known addresses, immutable contents, and stalled first use. You can stamp target tile indices into the current instruction after fixing the plan (regenerating whenever the queue changes) or read successor operands directly. Deduplicate by cache line and issue hints with [`prefetch_l2`](../../../Megatemplate/copy.py) (or TMA tile prefetches where supported). Keep formal loads, producer signals, dependency acquires, and page protocols intact.

**Pick the issuing warp and trigger from role timelines.** For the same tile, record hint issue, formal load/TMA issue, data readiness, and consumer first use. The gap between hint issue and formal load issue measures prefetch lead time—for instance, the loader may already have issued the next instruction's formal load while the storer is still draining the current one. Hints have no completion signal; data readiness still follows the formal copy's completion protocol.

- Choose a warp with slack. For example, attention's nondependent loader can prefetch subsequent O or UP weights after issuing KV transfers; at long contexts where it stays busy on KV, test issuing the same hint from an idle storer. Check that issuing hints never delays the current task's publication, page release, or slot reclaim.
- Compare trigger points on the same warp—immediately after issuing the current tile's transfers vs. after a stage publication. Issuing too early contends for bandwidth or gets evicted; issuing too late leaves no lead time. Never make the issuing warp wait on a successor that depends on its own publication or page release. If timing is right but traffic is too heavy, tune coverage, lookahead depth, or participating lanes.

**Isolate gains cleanly.** Toggle hints off to measure net prefetch benefit. To isolate trigger timing, fix FIFO, target tile, byte volume, and issuing warp while changing only the trigger event. To compare warps, hold the trigger event constant and verify actual issue timestamps; if both change, report the combined effect. Confirm per context which branch actually fires, then compare first-tile wait, current-task completion, L2 requests/hit rate, DRAM bytes, and full decode latency under comparable initial cache states and NCU cache-control settings.

Finish with uninstrumented full-decode timings using identical plan, state restoration, and contexts, verifying finite logits, cosine similarity, max absolute error, and RMSE—plus multi-step replay whenever cross-step state, pages, or barrier reuse changes.
