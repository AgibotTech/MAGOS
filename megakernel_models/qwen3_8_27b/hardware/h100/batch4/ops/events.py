"""Batch 4 software events for ten phased pages and 8192 B of scratch per slot.
Matvec output0..4096, single-word election flag at4096, residual5120..7168,
linear scratch7168..8192. Attention independently reuses the scratch region.
"""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Full-attention partition pipeline (same roles as the dense implementations).
SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL = range(6)
KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1 = 6, 7, 8, 9
MERGE_DECISION, MERGE_INPUT = 10, 11
ATTN_SEMAPHORES = 12

# Matvec ring pipeline: four two-row slots, one shared EMPTY per round.
MV_INPUT, MV_CONST, MV_DONE = 0, 1, 2
RING_FULL, RING_EMPTY = 3, 7
MV_SEMAPHORES = 8

# Linear-attention pipeline. LIN_INPUT covers the activation/state copy,
# LIN_CONST the per-layer scalars (A_log, dt_bias, norm weights, conv taps) and
# LIN_DONE the consumer completion the storer waits on.
LIN_INPUT, LIN_CONST, LIN_DONE, LIN_STATE_READY = 0, 1, 2, 3
# One TMA barrier per state page (load pipeline) and one counter per page
# (store pipeline), so a page can start/retire while the others are in flight.
LIN_STATE0, LIN_STATE1, LIN_STATE2, LIN_STATE3 = 4, 5, 6, 7
LIN_PAGE0, LIN_PAGE1, LIN_PAGE2, LIN_PAGE3 = 8, 9, 10, 11
LIN_SEMAPHORES = 12

# Matvec regions are disjoint; attention Q lives on page 9 and independently
# reuses scratch for FP32 scores, BF16 probabilities and FP32 split scales.
MAX_TILE_ROWS = 64               # widest streamed tile:64rows; A/B uses6tiles of16rows
MAX_RESIDUAL_ROWS = 64           # widest tile among O, Down and out_proj
SCRATCH_OUT, SCRATCH_RMS, SCRATCH_RESIDUAL, SCRATCH_LIN = 0, 4096, 5120, 7168
SCRATCH_BYTES = 8192             # 128-aligned; covers the attention staging area

LOADER_COPY_BEGIN, LOADER_COPY_END = 64, 65
IMMUTABLE_BEGIN, IMMUTABLE_END = 66, 67
STORE_BEGIN, STORE_END, SIGNAL = 68, 69, 70
CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE = 80, 96
RMS_BEGIN, RMS_END = 112, 113
# Linear-attention stage marks, in the same block as the dense RMS marks.
CONV_BEGIN, CONV_END, STATE_BEGIN, STATE_END = 114, 115, 116, 117
PAGE_BASE = 128                  # 3 roles x10pages x4words =128..247
PID_BASE = 380                   #10 physical page ids
KV_BASE = 404
NUM_PAGES, TIMING_WORDS = 10, 2048  # all129 reverse64 blocks at8192 fit KV records
# Re-exported streamed geometry: weights0..7, activationbanks8/9, no matvec sparepages.
from ..instructions import SPARE_FIRST   # noqa: E402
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
                'immutable_first_issue': 66, 'immutable_final_issue_or_observed_complete': 67,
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
        completion_semantics='For matvec, word67 follows the final copy issue. For attention it observes constant readiness after all KV copies have been issued. KV field 3 is unset. Consumer ready stamps observe the data barriers.')
