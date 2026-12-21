"""Role events, semaphore indices and slot scratch for Qwen3.5-4B.

Each opcode family reuses its semaphore and scratch allocation. Timing is
compiled out of the default decode measurement.
"""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Full-attention partition pipeline (same roles as the dense implementations).
SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL = range(6)
KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1 = 6, 7, 8, 9
MERGE_DECISION, MERGE_INPUT = 10, 11
ATTN_SEMAPHORES = 12

# Matvec ring pipeline: two four-row banks with independent FULL and EMPTY barriers.
MV_INPUT, MV_CONST, MV_DONE = 0, 1, 2
RING_FULL, RING_EMPTY = 3, 5
MV_SEMAPHORES = 7

# Linear-attention pipeline. LIN_INPUT covers the activation/state copy,
# LIN_CONST the per-layer scalars (A_log, dt_bias, norm weights, conv taps) and
# LIN_DONE the consumer completion the storer waits on.
LIN_INPUT, LIN_CONST, LIN_DONE, LIN_STATE_READY = 0, 1, 2, 3
LIN_SEMAPHORES = 4

# Reused per-family slot scratch: matvec quarters [0,1536), RMS
# [1536,1600), residual [1600,1632), linear workspace [1664,2688).
# Attention uses Q [0,4096), stats [4096,4224), winner flag at the end.
MAX_TILE_ROWS = 96               # OP_LIN_IN chunk 2: capacity for beta/decay rows; this model needs 64
SCRATCH_OUT, SCRATCH_RMS, SCRATCH_RESIDUAL, SCRATCH_LIN = 0, 1536, 1600, 1664
SCRATCH_BYTES = 6528             # 128-aligned; covers the attention staging area

LOADER_COPY_BEGIN, LOADER_COPY_END = 64, 65
IMMUTABLE_BEGIN, IMMUTABLE_END = 66, 67
STORE_BEGIN, STORE_END, SIGNAL = 68, 69, 70
CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE = 80, 96
RMS_BEGIN, RMS_END = 112, 113
# Linear-attention stage marks, in the same block as the dense RMS marks.
CONV_BEGIN, CONV_END, STATE_BEGIN, STATE_END = 114, 115, 116, 117
PAGE_BASE = 128                  # 3 roles x 13 pages x 4 words
PID_BASE = 380                   # room for 21 page IDs; 13 used
KV_BASE = 404
from ..instructions import NUM_PAGES
TIMING_WORDS = 1024
SPARE_FIRST = 10                 # matvec: 10..12 unused by the instruction itself
PHYSICAL_SM_WORD = 401
LOADER, LAUNCHER, STORER = 0, 1, 2

assert PAGE_BASE + 3 * NUM_PAGES * 4 <= PID_BASE
assert PID_BASE + NUM_PAGES <= PHYSICAL_SM_WORD < KV_BASE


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
    """WHOLE WARP: lane 0 returns all consumer-warp arrivals of this page."""
    cute.arch.sync_warp()
    if ctx.lane == 0:
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (role * NUM_PAGES + lid) * 4 + 2)
            ctx.record_value(PID_BASE + lid, ctx.pid(lid))
        ctx.finish_page(lid, ctx.cfg.consumer_warps)
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (role * NUM_PAGES + lid) * 4 + 3)


@cute.jit
def kv_mark(ctx, chunk, field: cutlass.Constexpr):
    if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
        if chunk < (TIMING_WORDS - KV_BASE) // 8:
            if ctx.lane == 0:
                ctx.record(KV_BASE + chunk * 8 + field)


def schema():
    return dict(
        timestamp_unit='ns since CTA start; normalize using each row words 0/1',
        roles={'dependent_loader': 0, 'nondependent_loader': 1, 'storer': 2},
        physical_sm_metadata_word=PHYSICAL_SM_WORD,
        events={'loader_copy_begin': 64, 'loader_copy_end': 65,
                'immutable_first_issue': 66, 'immutable_all_loaded': 67,
                'store_begin': 68, 'store_end': 69, 'output_signal': 70,
                'rms_begin': 112, 'rms_end': 113,
                'conv_begin': 114, 'conv_end': 115,
                'state_begin': 116, 'state_end': 117},
        consumer_ready=list(range(80, 96)), consumer_math_end=list(range(96, 112)),
        pages={'base': PAGE_BASE, 'pages': NUM_PAGES,
               'fields': ['wait_begin', 'ready_observed', 'release_begin', 'release_end'],
               'formula': 'base + (role * pages + logical_page) * 4 + field',
               'physical_id_metadata_base': PID_BASE,
               'matvec_ring': 'consumer final-round releases of the ring slots are not stamped'},
        kv={'base': KV_BASE, 'stride': 8, 'capacity': (TIMING_WORDS - KV_BASE) // 8,
            'fields': ['reuse_wait_begin', 'reuse_ready', 'load_issue',
                       'load_complete_observed', 'consumer0_wait_begin',
                       'consumer0_ready', 'consumer0_math_end', 'reserved']},
        completion_semantics='load complete is observed after transaction mbarrier completion')
