"""Semaphores, logical pages and timing words of the batch8 implementation."""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Dynamic mbarriers (per instruction slot).
# Indices are contiguous from 0: the VM invalidates semaphores [0, count).
SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY = 0, 1, 2, 3
SEM_PARTIAL, SEM_ACT, SEM_DONE = 4, 5, 6
MATVEC_SEMAPHORES = 7
KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1 = 7, 8, 9, 10
MERGE_DECISION, MERGE_INPUT, SCORE_READY0, SCORE_READY1 = 11, 12, 13, 14
ATTENTION_SEMAPHORES = 15

# Consumer-only named barrier (16 consumer warps); id 0 is the CTA barrier.
CONSUMER_BARRIER = 1

# Matvec logical pages: weights first, because they never wait for activations
# and should take the pages the previous instruction returns earliest.
MV_WEIGHT, MV_ACT, MV_RED = 0, 4, 6           # 0..3 weights, 4..5 activation x8, 6 split-K
MV_UNUSED = (7, 8, 9, 10)
# Attention logical pages.
AT_KV, AT_CONST, AT_RAW = 0, 8, 9             # K0..3/V4..7, norm+rope8, rawQKV9
AT_UNUSED = (6, 7)  # legacy names, unused by the current full128 attention
AT_MERGE_IN, AT_OUT = 8, 10                   # legacy merge names; current attention uses AT_RED10 for direct output
# Byte offsets inside the slot scratch (4 KiB).
SCRATCH_NORM, SCRATCH_OUT = 0, 2048           # matvec: RMS weight bf16 [1024]; fp32 [128] result
SCRATCH_RESIDUAL = 0                          # O/Down: residual bf16 [8 requests][16 rows]
OUT_MERGED = 2048                             # byte offset of merged bf16 heads in AT_OUT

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

# Full128 attention: K0..3,V4..7,const8,raw9,output10.
AT_RED = 10
