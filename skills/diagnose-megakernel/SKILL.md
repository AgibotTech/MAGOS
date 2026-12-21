---
name: diagnose-megakernel
description: Localize decode low-bandwidth windows and long tails using NSYS, NCU, role traces, and DAG wait chains, then choose GOS experiments, log evidence, and re-benchmark.
---

# Diagnose Decode Stalls and Choose the Next Experiment

Fix the candidate's model, hardware, batch, input state, DAG, FIFO, and kernel first. Reproduce the asset's uninstrumented GPU decode latency and full-vocabulary logits, recording context length, state restoration, and timing boundaries. Record serving TTFT and TPOT separately. For new models, build the instruction stream and page protocol on `Megatemplate` and provide per-task nominal GMEM byte counts as a function of context. [Build skill](../build-megakernel/SKILL.md)

GOS decomposes optimization into task **G**raph (DAG), **O**perator (kernel implementation), and **S**chedule (worker FIFO placement). Inspect the parent's role trace and whole-kernel NCU report before choosing a proposal. Store the loaded plan, capture commands, and reports under `searchwork/runs/`. One capture may be reused whenever implementation, DAG, FIFO, input, and context are identical.

## Select the Steady-State Launch

In the target backend's environment, set Bash array `app` to the benchmark command and `run` to the `searchwork` run directory. Inspect existing asset commands with `magos benchmark "$asset" "$engine" --print-command` (or `bash "$asset/run.sh" "$engine" --print-command`). Keep inputs, warmup, cache control, and state restoration identical, and capture NSYS and NCU separately.

```bash
mkdir -p "$run"
nsys profile --trace=cuda,nvtx --sample=none -o "$run/timeline" "${app[@]}"
nsys stats --report cuda_gpu_trace "$run/timeline.nsys-rep"
ncu --target-processes all --kernel-name-base demangled --kernel-name "regex:$kernel_regex" \
  --launch-skip "$skip" --launch-count 1 --cache-control none --clock-control none \
  --section SpeedOfLight --section MemoryWorkloadAnalysis --section SchedulerStats \
  --section WarpStateStats --metrics gpu__time_duration.sum,dram__bytes.sum,lts__t_sector_hit_rate.pct --export "$run/decode" "${app[@]}"
```

Use NSYS to separate compilation, prefill, buffer clears, warmup, and steady-state decode along the stream and launch sequence. NCU's `--launch-skip` counts prior launches matching its filter. If the benchmark wraps a post-restore decode launch with CUDA profiler start/stop markers, use the matching capture range. Pass distinct output directories when the benchmark requires a fresh directory. NSYS and NCU maintain independent launch counters and clock origins.

## Trace Real Wait Chains

Run `words, times = engine.profile()` on the same prefilled state with `timing="roles"` or `"fine"`, and save `trace/timing.pt` via `agent.trace.save_trace(run / "trace", words, times, fifos, ctx)`. Capture whole-kernel NCU separately. Role CSV traces are also supported. [Trace fields, page handoff, and PM alignment](../../agent/README.md#trace)

```bash
magos trace --asset "$asset" --profile "$run/trace" --out "$run/waits-$ctx.json"
ncu --import "$run/decode.ncu-rep" --page raw --csv --print-units base > "$run/counters.csv"
```

1. Inspect `trace.dag.blockers` and `trace.dag.chain`. From a waiter's start and ready timestamps, look up every input's publication time and recurse through the blocking producer's own inputs (pass `--task ID` to pick a specific consumer). Stop when timestamps are missing, tied, or out of order, and collect additional markers if needed. Check window coverage before ranking blockers. Because multiple waiters can stall concurrently, cumulative `waiter_us` does not equal physical SM idle time.
2. Cross-check `trace.longest_observed_role_intervals` and page waits. Separate controller issue, data publication, readiness observation, and consumer first use. Double buffering and prefetch allow adjacent instructions to overlap. Walk backward along the FIFO for the same role to see which warp issues the next transfer and when.
3. Read `gpu__time_duration.sum`, `dram__bytes.sum`, and related counters from the native NCU report. Divide total bytes by duration (ns) for average GB/s, and inspect shared bank conflicts, spills or local memory traffic, sector counts, throttles, stalls, and L2 hit rate. Preserve zeros and flag missing counters. Device-wide counters cannot be attributed to a single SM or opcode; ground hypotheses in PC samples, SASS, or same-launch PM windows.
4. Pick one falsifiable GOS hypothesis: **G** for publication granularity and [task splitting](../optimize-megakernel/references/dag.md), **O** for [pipelining and prefetch timing](../optimize-megakernel/references/operator.md), or **S** for [queue hoisting and worker migration](../optimize-megakernel/references/schedule.md). Screen unmeasured candidates on CPU with `magos schedule --asset "$asset" --estimate "$ctx" --cost-model unit bytes`.

## Optional PM Sampling

Only when you need to correlate DRAM bandwidth dips with specific task intervals, run a separate timed capture on a single steady-state launch and verify that the saved timing trace comes from that exact launch. Use a paired DRAM read/write counter supported by the device. In the example below, `timed_app` exports that launch's trace to `$run/pm-trace`. Use a standalone section to avoid extra replay passes (on H100, replace `bytes_op_` with `bytes_`).

```bash
mkdir -p "$run/sections"
section=megakernel_models/qwen3_06b/hardware/rtx5090/batch8/bandwidth/DramBandwidth.section
sed 's/bytes_op_/bytes_/g' "$section" > "$run/sections/DramBandwidth.section"
ncu --target-processes all --kernel-name "regex:$kernel_regex" --launch-skip "$skip" --launch-count 1 \
  --section-folder "$run/sections" --section DramBandwidth \
  --pm-sampling-interval 5000 --pm-sampling-max-passes 1 \
  --export "$run/pm" "${timed_app[@]}"
magos trace --asset "$asset" --profile "$run/pm-trace" \
  --pm "$run/pm.ncu-rep" --out "$run/aligned.json"
```

When the GPU supports `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum`, copy the section verbatim. Select multi-action entries with `--action`. Check `trace.pm.clock_halfwidth_us` and interpret overlap via sample support intervals. If multiple passes, dropped samples, or launch mismatches occur, analyze the captures separately. Pass `--window START_US END_US` to restrict role analysis to a specific window; omitting it analyzes the lowest-bandwidth DRAM sample (samples whose support crosses CTA boundaries are excluded from minimum ranking).

## Re-Benchmark and Log

Inspect `trace.dag` in `waits-$ctx.json`, combine it with hardware observations, and record the experiment following the [optimization log rules](../optimize-megakernel/SKILL.md). Disable tracing and re-verify full-vocabulary logits, state replay, and uninstrumented GPU decode latency across all contexts. Update published assets only after independent re-measurement confirms the win.
