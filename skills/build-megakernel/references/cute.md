# CuTe Compilation and Megakernel Protocol

Use the pinned CuTe DSL version for the target environment. After any compiler upgrade, re-verify dynamic control flow, pointer alignment, and CUDA Graph capture.

## Dynamic Control Flow and Addressing

- Inside dynamic `if` blocks or loops, call methods on `self`, runtime values, or frozen dataclasses. The compiler restricts mutable Python helper objects inside dynamic branches. Declare variables that survive branch merges before the branch and keep their types identical across all paths.
- Keep `ctx` read-only inside dynamic control flow. Bind a page tensor to a local variable before writing to its elements. Assigning directly through a helper return expression can cause the compiler to treat the entire `ctx` object as a dynamic branch output and fail compilation.
- `range(n)` generates a runtime loop whose induction variable cannot index static Python tuples. Use `cutlass.range_constexpr` for compile-time unrolling, and `cutlass.const_expr` to prune architecture-specific branches so the compiler only traces APIs supported on the target SM.
- Dynamic `return`, `break`, and `continue` have limited support in the current lowering path. Guard conditional work with `if` blocks instead, and keep loop-carried variable types and container shapes constant across iterations.
- Dynamic pointer arithmetic discards compiler alignment tracking. Verify every reachable address before reasserting alignment. Page helpers compute base alignment as `gcd(physical_page_stride, 128)`; also account for in-page offsets when selecting typed vector loads or bulk copies.

## Page Handoff and Cross-SM Publication

Every physical page returned by an instruction generation must receive exactly `cfg.page_arrivals` arrivals, including pages unused in that generation. Because `mbarrier_arrive` counts per calling thread, an entire warp calling it contributes 32 arrivals; use `ctx.warp_finish_page(lid, count)` so lane 0 accounts for the warp with an explicit count. `release_lid` must be a permutation of all logical page IDs matching the order in which the predecessor actually releases pages.

Configure sufficient dynamic semaphore capacity per slot. Initialize entries contiguously starting at index 0—either via lane 0 calling `init_semaphores` or the full controller warp calling `init_semaphores_parallel`—and return the initialized count so the VM invalidates each entry before slot reuse.

Partition global counters by producer set and data region. Lowering a shared counter's threshold only guarantees that *some* subset of producers arrived, not a specific one. When a consumer needs a particular region, wait on a counter scoped to that region. Even when only the final arriver publishes a reduction, the host DAG must retain edges from all contributors. Plain global loads and stores do not establish cross-SM ordering; use the template's release/acquire primitives so readiness implies data visibility.

## CUDA Graphs, Model Scale, and Resources

- Call `engine.prepare()` or run a warmup step before CUDA Graph capture to materialize DLPack launch arguments. `instruction.LaunchViews` caches queue and timing views by tensor object identity; keep underlying storage and shapes fixed across capture and replay.
- Check the maximum element offset reachable on every stacked tensor. Whenever offsets can exceed signed `int32` range, compute addresses in 64-bit coordinates and test through the final layer—widening only the stride type still allows 32-bit coordinate overflow.
- After changing tile sizes, inspect compiled register count, stack usage, and local memory traffic. If register pressure causes spills, split wide rows into smaller sequential tiles.
- Reserve model-specific timing fields in the event schema. Timestamps recorded after a prefetch reflect issue time; determine consumer data readiness strictly from the copy's completion protocol.

## Optional Dependency Header

`Megatemplate.instruction`'s standard dependency header reserves 3 wait slots by default. If you expand it, update the host encoder, decoder, collective DAG builder, and `signal_tile` with the same `wait_slots`, and ensure `instruction_words` fits header plus payload. Backends with custom instruction encodings can call `wait_ge` and `signal_add` directly and build their own DAG.
