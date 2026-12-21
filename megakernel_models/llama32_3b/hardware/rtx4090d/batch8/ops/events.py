"""Slot-local semaphores, pages and timing words for Llama-3.2-3B batch8.

Matvec and attention both declare15 semaphores. Attention7..10 control K-bank
copies,11..12 the partial reload,13 retained V-block release. SIMT matvec
keeps its weight/activation bank handshakes and explicit storer output path.
"""
import cutlass
import cutlass.cute as cute
from Megatemplate import timing as tm

# Dynamic mbarriers (per instruction slot).
# Indices are contiguous from 0: the VM invalidates semaphores [0, count).
SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY = 0, 1, 2, 3
SEM_PARTIAL, SEM_ACT, SEM_DONE = 4, 5, 6
# Matvec K-loop banks. A chunk c uses bank c & 1; the loader waits FREE before
# refilling a bank and flips FULL after issuing, the consumers the other way.
W_FULL0, W_FULL1, W_FREE0, W_FREE1 = 7, 8, 9, 10
A_FULL0, A_FULL1, A_FREE0, A_FREE1 = 11, 12, 13, 14
MATVEC_SEMAPHORES = 15
# Attention (unchanged from the 0.6B backend).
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
# RMSNorm pages: actual Llama3.2-3B hidden3072, each row6144 BF16 bytes,
# leaving2048 bytes in an8192-byte page. Runtime bounds use actual model dims.
RMS_X, RMS_W = 0, 1
RMS_UNUSED = (2, 3, 4, 5, 6, 7, 8, 9, 10)
# Attention logical pages.
AT_KV, AT_CONST, AT_RAW = 0, 8, 9             # K0..3,V4..7,RoPE8,current rawQKV9
AT_RETAINED_V = (6, 7)  # extra V pages; attention also uses pages1/3
AT_MERGE_IN, AT_OUT = 8, 10                   # legacy aliases; current HF128 uses direct output page10
# Byte offsets inside the slot scratch (4 KiB).
SCRATCH_RESIDUAL = 0                          # O/Down: residual bf16 [8 requests][16 rows]
SCRATCH_OUT = 2048                            # matvec: fp32 [16 rows][8 requests] result
# Retained legacy merged-output offset for resource assertions. Actual GQA3,
# D128 partial geometry is390 FP32 values (1560B); current HF128 attention
# directly writes its3x128 BF16 output on page10 and does not run that merge.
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

AT_RED = 10  # direct output/factors; legacy merge constants are inactive
