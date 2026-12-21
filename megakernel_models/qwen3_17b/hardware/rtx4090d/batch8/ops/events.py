"""Qwen3-1.7B Batch8 page roles and slot-local semaphores.

Attention K0..1 is read by warps0..7 and K2..3 by warps8..15.
Each64-key half has independent FULL and eight-reader FREE barriers.
V4..7 retains one FULL and sixteen-reader FREE. VM page returns remain
storer-owned after all consumers finish; physical page allocation is unchanged.
"""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Dynamic mbarriers (per instruction slot).
# Indices are contiguous from 0: the VM invalidates semaphores [0, count).
SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY = 0, 1, 2, 3
SEM_PARTIAL, SEM_ACT, SEM_DONE = 4, 5, 6
# Matvec K-loop banks: joined FULL counts both loaders after their copies;
# joined FREE counts all16 consumers after reading weights and activations.
# A chunk c uses bank c & 1; both loaders wait that bank's FREE before reuse.
W_FULL0, W_FULL1, W_FREE0, W_FREE1 = 7, 8, 9, 10
A_FULL0, A_FULL1, A_FREE0, A_FREE1 = 11, 12, 13, 14  # legacy aliases, unused by joined matvec
MATVEC_SEMAPHORES = 11
# Attention: K banks plus retained V-block lifetime.
KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1 = 7, 8, 9, 10
MERGE_DECISION, MERGE_INPUT, SCORE_READY0, SCORE_READY1 = 11, 12, 13, 14
ATTENTION_SEMAPHORES = 15
RMS_SEMAPHORES = 7                            # SEM_INPUT, SEM_CONST, SEM_DONE

# Consumer-only named barrier (16 consumer warps); id 0 is the CTA barrier.
CONSUMER_BARRIER = 1

# Matvec logical pages. A K chunk is ROWS(16) x K_TILE(512) bf16 = 16 KiB of
# weights (two pages) and BATCH(8) x K_TILE bf16 = 8 KiB of activation (one),
# double buffered; weights come first because they never wait for activations
# and should take the pages the previous instruction returns earliest.
MV_W0, MV_W1 = 0, 2                           # 0..1 and 2..3, two pages per bank
MV_A0, MV_A1 = 4, 5
MV_RED = 6                                    # 16 warps x 16 rows x 8 requests fp32
MV_UNUSED = (7, 8, 9, 10)
# RMSNorm logical pages: one request's hidden row and the shared norm row, both
# 2560 bf16 = 5120 B, one page each (two rows do not fit in one 8 KiB page).
RMS_X, RMS_W = 0, 1
RMS_UNUSED = (2, 3, 4, 5, 6, 7, 8, 9, 10)
# Attention logical pages.
AT_KV, AT_CONST, AT_RAW = 0, 8, 9             # K:0/2, V:1/3/6/7, constants/Q:4, current:5
AT_MERGE_IN, AT_OUT = 8, 10                   # 8..9 all partials (winner); 10 partial + merged output
# Byte offsets inside the slot scratch (4 KiB).
SCRATCH_RESIDUAL = 0                          # O/Down: residual bf16 [8 requests][16 rows]
SCRATCH_OUT = 2048                            # matvec: fp32 [16 rows][8 requests] result
# Byte offset of the merged bf16 heads inside AT_OUT, which also holds this
# task's own fp32 partial at offset 0. At gqa 4 a partial is 520 fp32 = 2080 B,
# so the 0.6B backend's 2048 would overlap it; RoleOps asserts both bounds.
OUT_MERGED = 4096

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

AT_RED = 10  # full128 attention direct output and FP32 factors
