"""Device-scope release/acquire counters and dependency waits."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import dsl_user_op

from . import timing as tm

from .instruction import MAX_WAITS, W_NWAIT, W_WAITS

SPIN_SLEEP_NS = 20


@dsl_user_op
def nanosleep(ns: int, *, loc=None, ip=None):
    """PTX nanosleep with a compile-time duration (not exposed by cute.arch)."""
    cute.arch.inline_ptx(f"nanosleep.u32 {int(ns)};", loc=loc, ip=ip)


@cute.jit
def wait_ge(bar: cute.Tensor, idx, target, *, sleep: cutlass.Constexpr = True):
    """ONE thread: spin until bar[idx] >= target (ld.acquire.gpu).

    Other threads of the CTA must synchronize with this thread (mbarrier,
    sync_warp) before reading the producer's data.
    """
    ptr = bar.iterator + idx
    v = cute.arch.load(ptr, Int32, sem="acquire", scope="gpu")
    while v < target:
        if cutlass.const_expr(sleep):
            nanosleep(SPIN_SLEEP_NS)
        v = cute.arch.load(ptr, Int32, sem="acquire", scope="gpu")


@cute.jit
def wait_header(ctx, bar: cute.Tensor, *, sleep: cutlass.Constexpr = True):
    """WHOLE WARP: wait for every header wait entry; lane i spins on counter
    first + i of each entry. Afterwards the whole CTA may read the data once it
    is ordered after this warp (sync_warp here, then e.g. an mbarrier)."""
    n = ctx.inst(W_NWAIT)
    if n > 0:
        if ctx.lane == 0:
            ctx.record(tm.T_DEP_WAIT, 0)
        for e in range(n):
            base = W_WAITS + 3 * e
            first, count, target = ctx.inst(base), ctx.inst(base + 1), ctx.inst(base + 2)
            for offset in range(ctx.lane, count, 32):
                wait_ge(bar, first + offset, target, sleep=sleep)
        cute.arch.sync_warp()
        if ctx.lane == 0:
            ctx.record(tm.T_DEP_WAIT, 1)
    cute.arch.sync_warp()


@cute.jit
def signal_add(bar: cute.Tensor, idx, n=1):
    """ONE thread: publish prior writes device-wide, then bar[idx] += n.

    Writes by other threads of this CTA are covered if they were ordered
    before this thread at CTA scope (e.g. this thread waited on an mbarrier
    they arrived on after writing).
    """
    cute.arch.atomic_add(bar.iterator + idx, Int32(n), sem="release", scope="gpu")

@cute.jit
def arrive_last(bar: cute.Tensor, idx, expected):
    """ONE thread: publish prior writes, bar[idx] += 1; returns Int32 1 iff this
    was arrival number `expected` (then every earlier arriver's published writes
    are visible to this thread: acq_rel RMW). For split-K style reductions where
    the last contributor finalizes. Other lanes must sync_warp before reading.
    """
    old = cute.arch.atomic_add(bar.iterator + idx, Int32(1), sem="acq_rel", scope="gpu")
    last = Int32(0)
    if old == expected - 1:
        last = Int32(1)
    return last

@cute.jit
def signal_tile(ctx, bar: cute.Tensor, tile, wait_slots: cutlass.Constexpr = MAX_WAITS):
    """ONE thread: tile `tile` of this instruction is complete and its data is
    ordered before this thread -> bump bar[base + tile // div] (if any)."""
    pos = W_WAITS + 3 * wait_slots
    base = ctx.inst(pos)
    if base >= 0:
        signal_add(bar, base + tile // ctx.inst(pos + 1))
        ctx.record(tm.T_SIGNAL)


@cute.jit
def wait_ge_poll(bar, idx, target):
    wait_ge(bar, idx, target, sleep=False)


@cute.jit
def wait_header_poll(ctx, bar):
    wait_header(ctx, bar, sleep=False)
