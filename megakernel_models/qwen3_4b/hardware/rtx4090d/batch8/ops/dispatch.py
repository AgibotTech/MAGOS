"""RTX4090 Qwen3-4B Batch8 real five-role MMA linear implementation.

BF16 weights/activations feed tensor-core MMA with FP32 accumulators. Weight
pages 0..3 and activation pages 4..5 alternate; all 16 consumers return each
bank before reuse. Page 6 holds reduced outputs, and the storer owns output
publication and page return. The inactive SIMT helper preserves the numerical
parent's observed HF 16/32-lane FMA implementation.

Attention uses full 128-key k8 QK/PV, CUTLASS online denominator order and
shape-specific Q/K RMS reductions. Its K0..3, V4..7, const8, rawQKV9 and
output10 pages are documented in attention.py. D81504 tasks, 114 rank/unit
queues, two instruction slots and full8256 KV capacity are retained.
"""
from Megatemplate import timing as tm

from Megatemplate.instruction import W_WAITS
from Megatemplate.sync import wait_ge_poll
from Megatemplate.sync import wait_header_poll as wait_header
from .weights import address_slot, parameter, qkv_row, gate_up_row
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute

from Megatemplate.arch.sm89 import _cp_async_chunk, cp_async_arrive, cp_async_g2s, cp_async_row
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import signal_tile
from Megatemplate.arch.sm89 import mbarrier_wait  # sm_89 has no mbarrier.try_wait
from Megatemplate.arch.sm89 import mbarrier_arrive  # sm_89: cute.arch's arrive is CTA-scoped
from ..instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, ROWS_PER_PAGE, UPGATE_ROWS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_RMS, OP_UPGATE,
    W_LAYER, W_NORM_ROW, W_REQUEST, W_START, partial_stride,
)
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE,
    MATVEC_SEMAPHORES, ATTENTION_SEMAPHORES, RMS_SEMAPHORES,
    W_FULL0, W_FREE0, A_FULL0, A_FREE0,
    KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1, MERGE_DECISION, MERGE_INPUT, SCORE_READY0, SCORE_READY1,
    MV_W0, MV_W1, MV_A0, MV_A1, MV_RED, MV_UNUSED, RMS_X, RMS_W, RMS_UNUSED,
    SCRATCH_OUT, SCRATCH_RESIDUAL, OUT_MERGED,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release, consumer_sync,
)


VEC = 8
MMA_M = 16


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


@dsl_user_op
def mma_16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0}, {$w1}, {$w2}, {$w3}}, {{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, "
        "{{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3], loc=loc, ip=ip)


@cute.jit
def store_partials(red: cute.Tensor, warp, c0, c1, c2, c3, lane):
    """Scatter one warp's 16x8 partial into red[warp, row, request] (F32)."""
    g = lane // 4
    t = lane % 4
    base = warp * (MMA_M * BATCH)
    red[base + g * BATCH + 2 * t] = c0
    red[base + g * BATCH + 2 * t + 1] = c1
    red[base + (g + 8) * BATCH + 2 * t] = c2
    red[base + (g + 8) * BATCH + 2 * t + 1] = c3


@cute.jit
def lane_run32(row: cute.Pointer, warp, lane):
    t = lane % 4
    address = row + (32 * warp + 8 * t)
    pointer = cute.make_ptr(Uint32, address.toint(), cute.AddressSpace.smem, assumed_align=16)
    source = cute.make_tensor(pointer, cute.make_layout(4))
    words = cute.make_fragment_like(source)
    cute.autovec_copy(source, words)
    return words


@cute.jit
def mma_slice32(lo, hi, x, c0, c1, c2, c3):
    for s in cutlass.range_constexpr(2):
        c0, c1, c2, c3 = mma_16816(
            lo[2 * s], hi[2 * s], lo[2 * s + 1], hi[2 * s + 1], x[2 * s], x[2 * s + 1], c0, c1, c2, c3
        )
    return c0, c1, c2, c3


@cute.jit
def sum_partials(red: cute.Tensor, nwarps: cutlass.Constexpr, index):
    acc = Float32(0.0)
    for w in cutlass.range_constexpr(nwarps):
        acc = acc + red[w * (MMA_M * BATCH) + index]
    return acc


REDUCE_WARPS = ROWS * BATCH // 32   # warps that sum the 16x8 tile


WARP_K = 32


class RoleOps(AttentionRoles):
    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        self.init_attention(cfg,dims)
        cw = cfg.consumer_warps
        assert cw == 16 and cfg.num_pages == 11 and cfg.page_bytes == 8192
        assert cfg.scratch_bytes == 4096 and cfg.max_dynamic_semaphores >= ATTENTION_SEMAPHORES
        assert WARP_K * cw == K_TILE
        assert ROWS_PER_PAGE * K_TILE * 2 == cfg.page_bytes
        assert ROWS * K_TILE * 2 == 2 * cfg.page_bytes        # one weight bank, two pages
        assert BATCH * K_TILE * 2 == cfg.page_bytes           # one activation bank, one page
        assert cw * ROWS * BATCH * 4 == cfg.page_bytes        # the partials, one page
        assert ROWS == 16 and UPGATE_ROWS * 2 == ROWS and REDUCE_WARPS == 4
        assert dims.hidden * 2 <= cfg.page_bytes              # an RMS row is one page
        assert SCRATCH_RESIDUAL + BATCH * ROWS * 2 <= SCRATCH_OUT
        assert SCRATCH_OUT + ROWS * BATCH * 4 <= cfg.scratch_bytes - 4
        # AT_OUT holds this task's fp32 partial at 0 and the merged bf16 heads
        # at OUT_MERGED; at gqa 4 the partial is 2080 B and would run into the
        # 0.6B backend's 2048.
        assert partial_stride(dims) * 4 <= OUT_MERGED
        assert OUT_MERGED + dims.gqa * dims.head_dim * 2 <= cfg.page_bytes
        assert PARTITIONS == 1 and dims.gqa == 4 and dims.head_dim == 128

    @cute.jit
    def init_semaphores(self, ctx, model):
        cw = self.cfg.consumer_warps
        cute.arch.mbarrier_init(ctx.sem(SEM_INPUT), 1)
        cute.arch.mbarrier_init(ctx.sem(SEM_WEIGHT), 1)
        cute.arch.mbarrier_init(ctx.sem(SEM_CONST), 1)
        cute.arch.mbarrier_init(ctx.sem(SEM_OUTPUT_READY), 1)
        cute.arch.mbarrier_init(ctx.sem(SEM_PARTIAL), cw)
        count = Int32(MATVEC_SEMAPHORES)
        if ctx.opcode == OP_ATTN:
            # One arrival from each independent Q/K norm+RoPE row warp.
            cute.arch.mbarrier_init(ctx.sem(SEM_ACT), self.dims.gqa + 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_DONE), cw)
            cute.arch.mbarrier_init(ctx.sem(KV_FULL0), 1)
            cute.arch.mbarrier_init(ctx.sem(KV_FULL1), 1)
            cute.arch.mbarrier_init(ctx.sem(KV_FREE0), cw // 2)  # K0..1: readers0..7
            cute.arch.mbarrier_init(ctx.sem(KV_FREE1), cw)
            cute.arch.mbarrier_init(ctx.sem(MERGE_DECISION), 1)
            cute.arch.mbarrier_init(ctx.sem(MERGE_INPUT), 1)
            cute.arch.mbarrier_init(ctx.sem(SCORE_READY0), cw // 2)  # K2..3: readers8..15
            cute.arch.mbarrier_init(ctx.sem(SCORE_READY1), cw)
            count = Int32(ATTENTION_SEMAPHORES)
        elif ctx.opcode == OP_RMS:
            # One warp does the row; SEM_ACT is unused but must exist, because
            # the VM invalidates the whole contiguous range [0, count).
            cute.arch.mbarrier_init(ctx.sem(SEM_ACT), 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_DONE), 1)
            count = Int32(RMS_SEMAPHORES)
        else:
            cute.arch.mbarrier_init(ctx.sem(SEM_ACT), 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_DONE), REDUCE_WARPS)
            # Both loaders arrive at FULL after their own group completes.
            # Each consumer releases the pair of banks with one FREE arrival.
            cute.arch.mbarrier_init(ctx.sem(W_FULL0), 2)
            cute.arch.mbarrier_init(ctx.sem(W_FULL0 + 1), 2)
            cute.arch.mbarrier_init(ctx.sem(W_FREE0), cw)
            cute.arch.mbarrier_init(ctx.sem(W_FREE0 + 1), cw)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_dependent_loader(ctx, model)
        elif ctx.opcode == OP_RMS:
            self.rms_dependent_loader(ctx, model)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_RMS:
            self.rms_nondependent_loader(ctx, model)
        else:
            self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_consumer(ctx, model)
        elif ctx.opcode == OP_RMS:
            self.rms_consumer(ctx, model)
        else:
            self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_storer(ctx, model)
        elif ctx.opcode == OP_RMS:
            self.rms_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)

    # ---- RMSNorm --------------------------------------------------------- #
    @cute.jit
    def rms_dependent_loader(self, ctx, model):
        """One request's hidden row, after its producer published."""
        d = self.dims
        wait_header(ctx, model.bar)
        page_wait(ctx, RMS_X, LOADER)
        mark(ctx, LOADER_COPY_BEGIN)
        cp_async_g2s(ctx.page_ptr(RMS_X, BFloat16),
                     model.hidden.iterator + ctx.inst(W_REQUEST) * d.hidden,
                     d.hidden * 2, ctx.lane)
        cp_async_arrive(ctx.sem(SEM_INPUT), ctx.lane)
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def rms_nondependent_loader(self, ctx, model):
        """The immutable norm weight row named by the payload."""
        d = self.dims
        page_wait(ctx, RMS_W, LAUNCHER)
        mark(ctx, IMMUTABLE_BEGIN)
        cp_async_g2s(ctx.page_ptr(RMS_W, BFloat16),
                     parameter(model.norms[ctx.inst(W_NORM_ROW)]),
                     d.hidden * 2, ctx.lane)
        cp_async_arrive(ctx.sem(SEM_CONST), ctx.lane)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def rms_consumer(self, ctx, model):
        d, warp, lane = self.dims, ctx.warp, ctx.lane
        n = d.hidden // (32 * VEC)
        mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mbarrier_wait(ctx.sem(SEM_CONST), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        x = ctx.page_tensor(RMS_X, BFloat16, cute.make_layout(d.hidden))
        weight = ctx.page_tensor(RMS_W, BFloat16, cute.make_layout(d.hidden))
        dst = model.normed[(ctx.inst(W_REQUEST), None)]
        gx, gw, go = (cute.zipped_divide(t, (VEC,)) for t in (x, weight, dst))
        scratch = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(n * 32 + 1))
        if warp < n:
            src = gx[(None, lane + warp * 32)]
            fragment = cute.make_fragment_like(src)
            cute.autovec_copy(src, fragment)
            v = fragment.load().to(Float32)
            scratch[warp * 32 + lane] = (v * v).reduce(cute.ReductionOp.ADD, Float32(0), 0)
        consumer_sync(ctx)
        if warp == 0:
            acc = Float32(0)
            for j in cutlass.range_constexpr(n):
                acc = acc + scratch[j * 32 + lane]
            ss = cute.arch.warp_reduction_sum(acc)
            if lane == 0:
                scratch[n * 32] = cute.math.rsqrt(ss / d.hidden + d.eps)
        consumer_sync(ctx)
        if warp < n:
            column = warp * 32 + lane
            src = gx[(None, column)]
            weights = gw[(None, column)]
            target = go[(None, column)]
            xf, wf = cute.make_fragment_like(src), cute.make_fragment_like(weights)
            cute.autovec_copy(src, xf)
            cute.autovec_copy(weights, wf)
            normalized = (xf.load().to(Float32) * scratch[n * 32]).to(BFloat16).to(Float32)
            result = cute.make_fragment_like(target)
            result.store((wf.load().to(Float32) * normalized).to(BFloat16))
            cute.autovec_copy(result, target)
        consumer_sync(ctx)
        if warp == 0 and lane == 0:
            mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def rms_storer(self, ctx, model):
        """Release the nine unused pages first, then publish the row."""
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            for lid in cutlass.range_constexpr(RMS_UNUSED[0], RMS_UNUSED[-1] + 1):
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        else:
            ctx.release_pages(RMS_UNUSED[0], RMS_UNUSED[-1] + 1)
            cute.arch.sync_warp()
        mbarrier_wait(ctx.sem(SEM_DONE), 0)
        mark(ctx, STORE_BEGIN)
        page_release(ctx, RMS_X, STORER)
        page_release(ctx, RMS_W, STORER)
        # W_START is a literal 0 for this opcode: all eight requests of a norm
        # publish tile 0 of the same counter.
        if ctx.lane == 0:
            signal_tile(ctx, model.bar, ctx.inst(W_START))
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)

    # ---- matvec ---------------------------------------------------------- #
    @cute.jit
    def row_ptr(self, ctx, first: cutlass.Constexpr, row: cutlass.Constexpr):
        """128 B-aligned SMEM start of BF16 row `row` of a staged chunk."""
        address = ctx.page_ptr(first + row // ROWS_PER_PAGE, BFloat16) + (row % ROWS_PER_PAGE) * K_TILE
        return cute.make_ptr(BFloat16, address.toint(), cute.AddressSpace.smem, assumed_align=128)

    @cute.jit
    def stage_chunk(self, ctx, src, row_stride: cutlass.Constexpr,
                    first: cutlass.Constexpr, n_rows: cutlass.Constexpr):
        """Issue one K_TILE chunk out of `n_rows` longer GMEM rows.

        `src` already points at the chunk's first element. Issue only: one
        cp.async group spans the whole chunk, so nothing between these issues
        can drain the transfers already in flight.
        """
        # A lane subgroup covers one contiguous row span. The row and column
        # coordinates are identical on the global and shared sides of the copy.
        for group in cutlass.range_constexpr(n_rows // (32 // 16)):
            row = group * (32 // 16) + ctx.lane // 16
            dst = ctx.page_ptr(first + row // ROWS_PER_PAGE, BFloat16) + (row % ROWS_PER_PAGE) * K_TILE
            inp = src + row * row_stride
            for segment in cutlass.range_constexpr(K_TILE // (8 * 16)):
                k = (segment * 16 + ctx.lane % 16) * 8
                _cp_async_chunk((dst + k).toint(), (inp + k).toint())

    @cute.jit
    def bank_wait(self, ctx, first: cutlass.Constexpr, npages: cutlass.Constexpr,
                  free_sem: cutlass.Constexpr, c: cutlass.Constexpr, role: cutlass.Constexpr):
        """Acquire a bank for chunk c: from the page pool first time round,
        from the consumers' FREE barrier afterwards.

        A bank is filled at chunks c, c+2, ...; the FREE completion this refill
        waits for is the one the consumers posted for chunk c-2, i.e. arrival
        number (c//2)-1.
        """
        if cutlass.const_expr(c < 2):
            for p in cutlass.range_constexpr(npages):
                page_wait(ctx, first + p, role)
        else:
            mbarrier_wait(ctx.sem(free_sem), ((c // 2) - 1) & 1)

    @cute.jit
    def weight_chunks(self, ctx, src, row_stride: cutlass.Constexpr, n_chunks: cutlass.Constexpr):
        """ROWS weight rows, chunk by chunk, alternating the two weight banks.

        Issue, drain, signal -- in that order, per chunk. Deepening this into a
        two-group pipeline (issue chunk c, then wait out c-1 with `pending=1`)
        is *slower* by 8-18%, measured; `searchwork/20261110_pipeline/` has the
        numbers. With only two banks, issuing c before signalling c-1 means
        acquiring bank c first, and that acquisition blocks on the consumers'
        FREE for chunk c-2 -- so the signal for c-1 ends up gated behind a
        consumer event. The loader is not the limiter here; the consumer is.
        """
        for c in cutlass.range_constexpr(n_chunks):
            bank = c & 1
            first = MV_W0 if bank == 0 else MV_W1
            self.bank_wait(ctx, first, 2, W_FREE0 + bank, c, LAUNCHER)
            self.stage_chunk(ctx, src + c * K_TILE, row_stride, first, ROWS)
            cp_async_arrive(ctx.sem(W_FULL0 + bank), ctx.lane)

    @cute.jit
    def weight_tile(self, ctx, src, row_stride: cutlass.Constexpr, n_chunks: cutlass.Constexpr, rows: cutlass.Constexpr):
        """ROWS weight rows, chunk by chunk, alternating the two weight banks.

        Issue, drain, signal -- in that order, per chunk. Deepening this into a
        two-group pipeline (issue chunk c, then wait out c-1 with `pending=1`)
        is *slower* by 8-18%, measured; `searchwork/20261110_pipeline/` has the
        numbers. With only two banks, issuing c before signalling c-1 means
        acquiring bank c first, and that acquisition blocks on the consumers'
        FREE for chunk c-2 -- so the signal for c-1 ends up gated behind a
        consumer event. The loader is not the limiter here; the consumer is.
        """
        for c in cutlass.range_constexpr(n_chunks):
            bank = c & 1
            first = MV_W0 if bank == 0 else MV_W1
            self.bank_wait(ctx, first, 2, W_FREE0 + bank, c, LAUNCHER)
            self.stage_chunk(ctx, src + c * K_TILE, row_stride, first, rows)
            cp_async_arrive(ctx.sem(W_FULL0 + bank), ctx.lane)

    @cute.jit
    def upgate_weight_chunks(self, ctx, gate, up, row_stride: cutlass.Constexpr,
                             n_chunks: cutlass.Constexpr):
        """The eight gate rows in the bank's first page, the same eight up rows
        in its second, so one m16 tile holds both and the reduction indices
        match the 0.6B epilogue."""
        for c in cutlass.range_constexpr(n_chunks):
            bank = c & 1
            first = MV_W0 if bank == 0 else MV_W1
            self.bank_wait(ctx, first, 2, W_FREE0 + bank, c, LAUNCHER)
            self.stage_chunk(ctx, gate + c * K_TILE, row_stride, first, UPGATE_ROWS)
            self.stage_chunk(ctx, up + c * K_TILE, row_stride, first + 1, UPGATE_ROWS)
            cp_async_arrive(ctx.sem(W_FULL0 + bank), ctx.lane)

    @cute.jit
    def act_chunks(self, ctx, model, src, row_stride: cutlass.Constexpr,
                   n_chunks: cutlass.Constexpr, split: cutlass.Constexpr, tile, phased: cutlass.Constexpr=False):
        """The eight requests' slice of each chunk, alternating activation banks.

        O and Down also need this tile's residual rows. They ride in chunk 0's
        cp.async group rather than a group of their own, so they cost no extra
        drain; `cp_async_arrive` has already waited them out when SEM_INPUT is
        flipped, which is what the storer reads them behind.
        """
        d = self.dims
        for c in cutlass.range_constexpr(n_chunks):
            if cutlass.const_expr(phased):
                if ctx.lane==0:
                    wait_ge_poll(model.bar,ctx.inst(W_WAITS)+c,ctx.inst(W_WAITS+2))
                cute.arch.sync_warp()
            bank = c & 1
            first = MV_A0 if bank == 0 else MV_A1
            self.bank_wait(ctx, first, 1, W_FREE0 + bank, c, LOADER)
            self.stage_chunk(ctx, src + c * K_TILE, row_stride, first, BATCH)
            if cutlass.const_expr(split):
                if cutlass.const_expr(c == 0):
                    # ROWS halves per request, contiguous in scratch but d.hidden
                    # apart in GMEM. 32 B is two chunks, so two lanes share a row;
                    # one lane per row would scatter the warp over eight sectors.
                    row_start, row_count = tile * ROWS, Int32(ROWS)
                    if ctx.opcode == OP_DOWN:
                        row_start, row_count = ctx.inst(16), ctx.inst(17)
                    if ctx.lane < BATCH * 2 and (ctx.lane % 2) * 8 < row_count:
                        b = ctx.lane // 2
                        cp_async_row(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2 + b * ROWS,
                                     model.hidden.iterator + b * d.hidden + row_start,
                                     ROWS * 2, ctx.lane % 2, 2)
            cp_async_arrive(ctx.sem(W_FULL0 + bank), ctx.lane)
            if cutlass.const_expr(c == 0):
                if ctx.lane == 0:
                    mbarrier_arrive(ctx.sem(SEM_INPUT))

    @cute.jit
    def matvec_dependent_loader(self, ctx, model):
        """Dependent activation (and the O/Down residual) after publication."""
        d, op = self.dims, ctx.opcode
        tile = ctx.inst(W_START)
        if op != OP_DOWN and op != OP_OPROJ:
            wait_header(ctx, model.bar)
        mark(ctx, LOADER_COPY_BEGIN)
        if op == OP_OPROJ:
            self.act_chunks(ctx, model, model.attn_out.iterator, d.q_dim,
                            d.q_dim // K_TILE, True, tile, True)
        elif op == OP_DOWN:
            self.act_chunks(ctx, model, model.silu_out.iterator, d.inter,
                            d.inter // K_TILE, True, tile, True)
        else:
            self.act_chunks(ctx, model, model.normed.iterator, d.hidden,
                            d.hidden // K_TILE, False, tile)
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def prepare_slot(self, ctx, model):
        if ctx.lane < 2:
            self.resolve_weight(ctx.slot, model, ctx.lane)

    @cute.jit
    def resolve_weight(self, slot, model, lane):
        # Store addresses in unused tail words before publishing the instruction.
        # The queue and the referenced parameters stay independent of this slot.
        d = self.dims
        op = slot.instruction[0]
        layer = slot.instruction[W_LAYER]
        tile = slot.instruction[W_START]
        if op == OP_UPGATE:
            ptr = gate_up_row(model, d, layer, lane * d.inter + tile * UPGATE_ROWS)
            address_slot(slot, lane).store(ptr.toint())
        elif lane == 0:
            if op == OP_QKV:
                address_slot(slot, 0).store(qkv_row(model, d, layer, tile * ROWS).toint())
            elif op == OP_OPROJ:
                ptr = parameter(model.w_o[layer]) + tile * ROWS * d.q_dim
                address_slot(slot, 0).store(ptr.toint())
            elif op == OP_DOWN:
                ptr = parameter(model.w_down[layer]) + slot.instruction[16] * d.inter
                address_slot(slot, 0).store(ptr.toint())
            elif op == OP_LMHEAD:
                address_slot(slot, 0).store(model.w_lm[(tile * ROWS, None)].iterator.toint())

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        """The weight tile; immutable, so it never waits on a counter."""
        d, op = self.dims, ctx.opcode
        layer, tile = ctx.inst(W_LAYER), ctx.inst(W_START)
        mark(ctx, IMMUTABLE_BEGIN)
        if op == OP_QKV:
            self.weight_chunks(ctx, parameter(address_slot(ctx.slot, 0).load()),
                               d.hidden, d.hidden // K_TILE)
        elif op == OP_OPROJ:
            self.weight_chunks(ctx, parameter(address_slot(ctx.slot, 0).load()),
                               d.q_dim, d.q_dim // K_TILE)
        elif op == OP_UPGATE:
            self.upgate_weight_chunks(
                ctx, parameter(address_slot(ctx.slot, 0).load()),
                parameter(address_slot(ctx.slot, 1).load()),
                d.hidden, d.hidden // K_TILE)
        elif op == OP_DOWN:
            ptr = parameter(address_slot(ctx.slot, 0).load())
            if ctx.inst(17) == 8:
                self.weight_tile(ctx, ptr, d.inter, d.inter // K_TILE, 8)
            else:
                self.weight_tile(ctx, ptr, d.inter, d.inter // K_TILE, ROWS)
        else:
            self.weight_chunks(ctx, parameter(address_slot(ctx.slot, 0).load()),
                               d.hidden, d.hidden // K_TILE)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def consume_chunks(self, ctx, n_chunks: cutlass.Constexpr, half: cutlass.Constexpr = False):
        """Reduce `n_chunks` staged chunks into this warp's 16x8 accumulators."""
        warp, lane = ctx.warp, ctx.lane
        g = lane // 4
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        for c in cutlass.range_constexpr(n_chunks):
            bank = c & 1
            wb = MV_W0 if bank == 0 else MV_W1
            ab = MV_A0 if bank == 0 else MV_A1
            mbarrier_wait(ctx.sem(W_FULL0 + bank), (c // 2) & 1)
            # A bank's rows 0..7 are its first page and 8..15 its second, so the
            # mma's two A rows g and g+8 are the SAME dynamic offset in the two
            # pages -- no dynamic page id is ever needed.
            lo = lane_run32(self.bank_row(ctx, wb, g), warp, lane)
            hi = lo
            if cutlass.const_expr(not half):
                hi = lane_run32(self.bank_row(ctx, wb + 1, g), warp, lane)
            x = lane_run32(self.bank_row(ctx, ab, g), warp, lane)
            # Every lane's reads of both banks precede the one warp arrival.
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(W_FREE0 + bank))
            c0, c1, c2, c3 = mma_slice32(lo, hi, x, c0, c1, c2, c3)
        return c0, c1, c2, c3

    @cute.jit
    def bank_row(self, ctx, page: cutlass.Constexpr, row):
        """128 B-aligned SMEM start of a dynamic row 0..7 of one staged page."""
        address = ctx.page_ptr(page, BFloat16) + row * K_TILE
        return cute.make_ptr(BFloat16, address.toint(), cute.AddressSpace.smem, assumed_align=128)

    @cute.jit
    def matvec_consumer(self,ctx,model):
        self.matvec_tensor_consumer(ctx,model)

    @cute.jit
    def matvec_tensor_consumer(self, ctx, model):
        """K loop in registers, then the fixed-order reduction and epilogue."""
        d, cw, op = self.dims, self.cfg.consumer_warps, ctx.opcode
        warp, lane = ctx.warp, ctx.lane
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        # QKV, UpGate and LM all reduce K = hidden; only O and Down differ.
        if op == OP_OPROJ:
            c0, c1, c2, c3 = self.consume_chunks(ctx, d.q_dim // K_TILE)
        elif op == OP_DOWN:
            if ctx.inst(17) == 8:
                c0, c1, c2, c3 = self.consume_chunks(ctx, d.inter // K_TILE, True)
            else:
                c0, c1, c2, c3 = self.consume_chunks(ctx, d.inter // K_TILE)
        else:
            c0, c1, c2, c3 = self.consume_chunks(ctx, d.hidden // K_TILE)
        mark(ctx, CONSUMER_READY_BASE + warp)
        cute.arch.sync_warp()
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        red = ctx.page_tensor(MV_RED, Float32, cute.make_layout(cw * ROWS * BATCH))
        store_partials(red, warp, c0, c1, c2, c3, lane)
        consumer_sync(ctx)
        if warp < REDUCE_WARPS:
            tid = warp * 32 + lane
            out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                                   cute.make_layout(ROWS * BATCH))
            if op == OP_UPGATE:
                if tid < UPGATE_ROWS * BATCH:
                    gate = round_bf16(sum_partials(red, cw, tid))
                    up = round_bf16(sum_partials(red, cw, tid + UPGATE_ROWS * BATCH))
                    silu = round_bf16(gate / (Float32(1.0) + cute.math.exp(-gate)))
                    out[tid] = round_bf16(silu * up)
            else:
                # Including O and Down: with no split-K the sum IS the projection
                # output, so it is rounded to bf16 exactly where HF rounds it,
                # before the residual add.
                out[tid] = round_bf16(sum_partials(red, cw, tid))
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def matvec_storer(self, ctx, model):
        """Own the partial page and all releases; write outputs; publish counters."""
        op, lane = ctx.opcode, ctx.lane
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            for lid in cutlass.range_constexpr(MV_UNUSED[0], MV_UNUSED[-1] + 1):
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        else:
            ctx.release_pages(MV_UNUSED[0], MV_UNUSED[-1] + 1)
            cute.arch.sync_warp()
        page_wait(ctx, MV_RED, STORER)
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            for lid in cutlass.range_constexpr(MV_W0, MV_A1 + 1):
                page_release(ctx, lid, STORER)
        else:
            if ctx.lane <= MV_A1 - MV_W0:
                ctx.finish_page(MV_W0 + ctx.lane, ctx.cfg.consumer_warps)
            cute.arch.sync_warp()
        mbarrier_wait(ctx.sem(SEM_DONE), 0)
        page_release(ctx, MV_RED, STORER)
        # The residual rows arrived in scratch with the first activation chunk.
        mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(ROWS * BATCH))
        tile = ctx.inst(W_START)
        b = lane // 4
        if op == OP_UPGATE:
            # Lane = (request lane // 4, rows 2 * (lane % 4) .. + 1) of the eight rows.
            r0 = 2 * (lane % 4)
            mine = cute.make_rmem_tensor((2,), BFloat16)
            for j in cutlass.range_constexpr(2):
                mine[j] = out[(r0 + j) * BATCH + b].to(BFloat16)
            base = model.silu_out[(b, None)].iterator + tile * UPGATE_ROWS + r0
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=4)
            cute.autovec_copy(mine, cute.make_tensor(ptr, cute.make_layout(2)))
        elif op == OP_OPROJ or op == OP_DOWN:
            # Lane = (request lane // 4, rows 4 * (lane % 4) .. + 3). No split-K:
            # the residual add lands straight in `hidden`.
            r0 = 4 * (lane % 4)
            residual = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2,
                                        cute.make_layout(BATCH * ROWS))
            row_start, row_count = tile * ROWS, Int32(ROWS)
            if ctx.opcode == OP_DOWN:
                row_start, row_count = ctx.inst(16), ctx.inst(17)
            if r0 < row_count:
                for j in cutlass.range_constexpr(4):
                    model.hidden[(b, row_start + r0 + j)] = (
                        residual[b * ROWS + r0 + j].to(Float32)
                        + out[(r0 + j) * BATCH + b]).to(BFloat16)
        elif op == OP_QKV:
            r0 = 4 * (lane % 4)
            mine = cute.make_rmem_tensor((4,), BFloat16)
            for j in cutlass.range_constexpr(4):
                mine[j] = out[(r0 + j) * BATCH + b].to(BFloat16)
            base = model.qkv_out[(b, None)].iterator + tile * ROWS + r0
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=8)
            cute.autovec_copy(mine, cute.make_tensor(ptr, cute.make_layout(4)))
        else:
            r0 = 4 * (lane % 4)
            mine = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                mine[j] = out[(r0 + j) * BATCH + b]
            base = model.logits[(b, None)].iterator + tile * ROWS + r0
            ptr = cute.make_ptr(Float32, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(mine, cute.make_tensor(ptr, cute.make_layout(4)))
        cute.arch.sync_warp()
        if lane == 0:
            signal_tile(ctx, model.bar, tile)
        if ctx.inst(W_SIG_BASE) >= 0:
            mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
