"""Semaphores, logical pages and timing words of the Llama-3.1-8B batch8 implementation."""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Dynamic mbarriers (per instruction slot).
# Indices are contiguous from 0: the VM invalidates semaphores [0, count).
SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY = 0, 1, 2, 3
SEM_PARTIAL, SEM_ACT, SEM_DONE = 4, 5, 6
SEM_WREAD = 7          # matvec: every consumer warp holds its weight fragments in registers
MATVEC_SEMAPHORES = 8
KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1 = 8, 9, 10, 11
MERGE_DECISION, MERGE_INPUT, SCORE_READY0, SCORE_READY1 = 12, 13, 14, 15
ATTENTION_SEMAPHORES = 16

# Consumer-only named barrier (16 consumer warps); id 0 is the CTA barrier.
CONSUMER_BARRIER = 1

# Matvec logical pages. A 64-row x K=512 BF16 weight tile is 64 KiB: eight pages,
# eight 1 KiB rows each. The eight requests' K=512 activation slice is one page,
# the sixteen warps' 16x8 fp32 partials one page, and page 10 holds the reduced
# fp32 [64 x 8] chunk result for the storer (released last). Norm-site sums of
# squares (64 tiles x 8 requests fp32, 2 KiB) travel with the activations into
# the slot scratch; scratch cannot hold both them and the 2 KiB result.
MV_WEIGHT, MV_ACT, MV_RED, MV_OUT = 0, 8, 9, 10
MV_PAGES = 11
ROWS_PER_PAGE = 8
# Attention logical pages: two K/V banks of 32 tokens x 128 dims (8 KiB each).
AT_KV, AT_CONST, AT_RAW, AT_RED = 0, 4, 5, 6   # 0..3 banks, 4 q/k-norm + RoPE, 5 raw q/k/v, 6 PV partials
AT_UNUSED = (7, 8, 9, 10)
# Byte offsets inside the slot scratch (4 KiB).
SCRATCH_STATS = 0                              # matvec: norm-site stats fp32 [64 tiles x 8]
SCRATCH_RESIDUAL = 2048                        # O/Down: residual bf16 [8 requests][64 rows]

LOADER_COPY_BEGIN, LOADER_COPY_END = 64, 65
IMMUTABLE_BEGIN, IMMUTABLE_END = 66, 67
STORE_BEGIN, STORE_END, SIGNAL = 68, 69, 70
CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE = 80, 96
PAGE_BASE, PID_BASE = 128, 320
NUM_PAGES, TIMING_WORDS = 11, 1024
PHYSICAL_SM_WORD = 335
LOADER, LAUNCHER, STORER = 0, 1, 2


@cute.jit
def mark(ctx, word):
    if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
        if ctx.lane == 0:
            ctx.record(word)


@cute.jit
def page_wait(ctx, lid, role: cutlass.Constexpr):
    mark(ctx, PAGE_BASE + (role * NUM_PAGES + lid) * 4)
    ctx.wait_page(lid)
    cute.arch.sync_warp()
    if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
        if ctx.lane == 0:
            ctx.record(PAGE_BASE + (role * NUM_PAGES + lid) * 4 + 1)
            ctx.record_value(PID_BASE + lid, ctx.pid(lid))


@cute.jit
def page_release(ctx, lid, role: cutlass.Constexpr):
    # One warp releases on behalf of every consumer after their last access.
    cute.arch.sync_warp()
    if ctx.lane == 0:
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (role * NUM_PAGES + lid) * 4 + 2)
            ctx.record_value(PID_BASE + lid, ctx.pid(lid))
        ctx.finish_page(lid, ctx.cfg.consumer_warps)
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (role * NUM_PAGES + lid) * 4 + 3)


@cute.jit
def consumer_sync(ctx):
    """All 16 consumer warps; every consumer warp must call it equally often."""
    cute.arch.barrier(barrier_id=CONSUMER_BARRIER, number_of_threads=ctx.cfg.consumer_warps * 32)


def schema():
    return dict(timestamp_unit='ns since CTA start; normalize using each row words 0/1',
        roles={'dependent_loader': 0, 'nondependent_loader': 1, 'storer': 2},
        physical_sm_metadata_word=PHYSICAL_SM_WORD,
        events={'loader_copy_begin': 64, 'loader_copy_end': 65, 'immutable_first_issue': 66,
                'immutable_all_loaded': 67, 'store_begin': 68, 'store_end': 69, 'output_signal': 70},
        consumer_ready=list(range(80, 96)), consumer_math_end=list(range(96, 112)),
        pages={'base': PAGE_BASE, 'pages': NUM_PAGES,
               'fields': ['wait_begin', 'ready_observed', 'release_begin', 'release_end'],
               'formula': 'base + (role * pages + logical_page) * 4 + field',
               'physical_id_metadata_base': PID_BASE})
