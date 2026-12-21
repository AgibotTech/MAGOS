"""Qwen3-1.7B batch8 five-role numerical operators.

Body matvecs use BF16 MMA with FP32 accumulation. Outputs close to a BF16
rounding midpoint are recomputed with the original 16-lane sequential FMA
and shuffle tree before BF16 epilogues. O/LM keep their measured MMA path.
The per-opcode rounding thresholds are empirical;
acceptance uses finite per-request HF logits, matching top-1 and cosine >= 0.98.
"""
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute

from Megatemplate.instruction import W_SIG_BASE, W_WAITS
from Megatemplate.sync import arrive_last, signal_add, signal_tile, wait_ge, wait_header
from Megatemplate.arch.sm89 import hinted_copy as native_row_copy, cp_async_arrive, cp_async_g2s, cp_async_row, mbarrier_arrive, mbarrier_wait
from ..instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, ROWS_PER_PAGE, UPGATE_ROWS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_RMS, OP_UPGATE,
    W_LAYER, W_NORM_ROW, W_REQUEST, W_START, partial_stride,
)
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE,
    MATVEC_SEMAPHORES, ATTENTION_SEMAPHORES, RMS_SEMAPHORES,
    W_FULL0, W_FREE0,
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
def bf16_midpoint(x, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "{ .reg .b32 bits; mov.b32 bits, {$r0}; "
        "and.b32 bits, bits, 0xffff0000; or.b32 bits, bits, 0x8000; mov.b32 {$w0}, bits; }",
        write_only_types=[Float32], read_only_args=[Float32(x)], loc=loc, ip=ip)


@cute.jit
def _vec(grouped, j: cutlass.Constexpr, lane):
    """One lane-strided 16 B vector of a tensor already grouped by VEC."""
    src = grouped[(None, lane + 32 * j)]
    f = cute.make_fragment_like(src)
    cute.autovec_copy(src, f)
    return f


@cute.jit
def rms_row(x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, eps: cutlass.Constexpr, lane):
    """Two-pass RMSNorm rounds to BF16 before weight multiplication."""
    gx, gw, go = (cute.zipped_divide(t, (VEC,)) for t in (x, w, out))
    n = cute.size(x) // (32 * VEC)
    ss = Float32(0.0)
    for j in cutlass.range_constexpr(n):
        xf = _vec(gx, j, lane).load().to(Float32)
        ss = ss + (xf * xf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    ss = cute.arch.warp_reduction_sum(ss)
    rstd = cute.math.rsqrt(ss / cute.size(x) + eps)
    for j in cutlass.range_constexpr(n):
        normed = (_vec(gx, j, lane).load().to(Float32) * rstd).to(BFloat16).to(Float32)
        value = (_vec(gw, j, lane).load().to(Float32) * normed).to(BFloat16)
        dst = go[(None, lane + 32 * j)]
        f = cute.make_fragment_like(dst)
        f.store(value)
        cute.autovec_copy(f, dst)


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
def dense_lane_run(address):
    ptr = cute.make_ptr(Uint32, address.toint(), cute.AddressSpace.gmem, assumed_align=16)
    src = cute.make_tensor(ptr, cute.make_layout(4))
    dst = cute.make_fragment_like(src)
    cute.autovec_copy(src, dst)
    return dst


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
        assert PARTITIONS == 1 and dims.gqa == 2 and dims.head_dim == 128

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Previous instruction's actual release order (see the storers)."""
        lid = Int32(rank)
        if ctx.opcode == OP_ATTN:
            # All11 pages are live: K0..3/V4..7/const8/raw9/output10.
            # Storer returns0..10 after SEM_DONE, matching this mapping.
            lid = Int32(rank)
        elif ctx.opcode == OP_RMS:
            # Unused 2..10 first, then the hidden row 0 and the norm row 1.
            if rank < 9:
                lid = rank + 2
            else:
                lid = rank - 9
        else:
            # Unused 7..10; weight banks 0..3 and activation banks 4..5; partials 6.
            if rank < 4:
                lid = rank + 7
            elif rank < 10:
                lid = rank - 4
            else:
                lid = Int32(MV_RED)
        return lid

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
            # O and Down stage both operands. Other projections read normalized
            # activations in consumer registers, so only the weight warp publishes FULL.
            arrivals=Int32(1)
            if ctx.opcode==OP_OPROJ or ctx.opcode==OP_DOWN:
                arrivals=Int32(2)
            cute.arch.mbarrier_init(ctx.sem(W_FULL0), arrivals)
            cute.arch.mbarrier_init(ctx.sem(W_FULL0 + 1), arrivals)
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
                     model.norms[(ctx.inst(W_NORM_ROW), None)].iterator,
                     d.hidden * 2, ctx.lane)
        cp_async_arrive(ctx.sem(SEM_CONST), ctx.lane)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def rms_consumer(self, ctx, model):
        """Warp 0 normalizes the row straight into `normed`; the rest idle.

        The row is one warp's work either way: splitting it would need a
        cross-warp reduction for the sum of squares, and the task is bounded by
        the two 5 KiB copies, not by the arithmetic.
        """
        d = self.dims
        if ctx.warp == 0:
            mbarrier_wait(ctx.sem(SEM_INPUT), 0)
            mbarrier_wait(ctx.sem(SEM_CONST), 0)
            mark(ctx, CONSUMER_READY_BASE)
            x = ctx.page_tensor(RMS_X, BFloat16, cute.make_layout(d.hidden))
            w = ctx.page_tensor(RMS_W, BFloat16, cute.make_layout(d.hidden))
            rms_row(x, w, model.normed[(ctx.inst(W_REQUEST), None)], d.eps, ctx.lane)
            cute.arch.sync_warp()
            if ctx.lane == 0:
                mbarrier_arrive(ctx.sem(SEM_DONE))
            mark(ctx, CONSUMER_MATH_END_BASE)

    @cute.jit
    def rms_storer(self, ctx, model):
        """Release the nine unused pages first, then publish the row."""
        for lid in cutlass.range_constexpr(RMS_UNUSED[0], RMS_UNUSED[-1] + 1):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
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
        if cutlass.const_expr(first < MV_A0):
            # Four lanes fetch one 64-byte line in each of eight native rows.
            for batch in cutlass.range_constexpr(n_rows // 8):
                row = batch * 8 + ctx.lane // 4
                dst = self.row_ptr(ctx, first, row)
                for line in cutlass.range_constexpr(K_TILE // 32):
                    k = line * 32 + (ctx.lane % 4) * 8
                    native_row_copy(dst + k, src + row * row_stride + k)
        else:
            for r in cutlass.range_constexpr(n_rows):
                cp_async_g2s(self.row_ptr(ctx, first, r), src + r * row_stride, K_TILE * 2, ctx.lane)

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
                   n_chunks: cutlass.Constexpr, split: cutlass.Constexpr, tile, phased_o: cutlass.Constexpr=False):
        """The eight requests' slice of each chunk, alternating activation banks.

        O and Down also need this tile's residual rows. They ride in chunk 0's
        cp.async group rather than a group of their own, so they cost no extra
        drain; `cp_async_arrive` has already waited them out when SEM_INPUT is
        flipped, which is what the storer reads them behind.
        """
        d = self.dims
        for c in cutlass.range_constexpr(n_chunks):
            if cutlass.const_expr(phased_o):
                if ctx.lane==0:
                    wait_ge(model.bar, ctx.inst(W_WAITS)+c, ctx.inst(W_WAITS+2))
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
                    if ctx.lane < BATCH * 2:
                        b = ctx.lane // 2
                        cp_async_row(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2 + b * ROWS,
                                     model.hidden.iterator + b * d.hidden + tile * ROWS,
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
        if op != OP_OPROJ and op != OP_DOWN:
            wait_header(ctx, model.bar)
        mark(ctx, LOADER_COPY_BEGIN)
        if op == OP_OPROJ:
            self.act_chunks(ctx, model, model.attn_out.iterator, d.q_dim,
                            d.q_dim // K_TILE, True, tile, True)
        elif op == OP_DOWN:
            if tile>=114:
                src=model.silu_out.iterator+ctx.inst(16)*1024
                self.act_chunks(ctx,model,src,d.inter,2,True,tile,True)
            else:
                self.act_chunks(ctx, model, model.silu_out.iterator, d.inter,d.inter//K_TILE,True,tile,True)
        else:
            # Only the immutable weight warp fills the two FULL banks.
            for lid in cutlass.range_constexpr(MV_A0,MV_A1+1):
                page_wait(ctx,lid,LOADER)
            if ctx.lane==0:
                mbarrier_arrive(ctx.sem(SEM_INPUT))
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        """The weight tile; immutable, so it never waits on a counter."""
        d, op = self.dims, ctx.opcode
        layer, tile = ctx.inst(W_LAYER), ctx.inst(W_START)
        mark(ctx, IMMUTABLE_BEGIN)
        if op == OP_QKV:
            self.weight_chunks(ctx, model.w_qkv[(layer, tile * ROWS, None)].iterator,
                               d.hidden, d.hidden // K_TILE)
        elif op == OP_OPROJ:
            self.weight_chunks(ctx, model.w_o[(layer, tile * ROWS, None)].iterator,
                               d.q_dim, d.q_dim // K_TILE)
        elif op == OP_UPGATE:
            self.upgate_weight_chunks(
                ctx, model.w_gu[(layer, tile * UPGATE_ROWS, None)].iterator,
                model.w_gu[(layer, d.inter + tile * UPGATE_ROWS, None)].iterator,
                d.hidden, d.hidden // K_TILE)
        elif op == OP_DOWN:
            ptr=model.w_down[(layer,tile*ROWS,None)].iterator
            if tile>=114:
                self.weight_chunks(ctx,ptr+ctx.inst(16)*1024,d.inter,2)
            else:
                self.weight_chunks(ctx,ptr,d.inter,d.inter//K_TILE)
        else:
            self.weight_chunks(ctx, model.w_lm[(tile * ROWS, None)].iterator,
                               d.hidden, d.hidden // K_TILE)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def consume_chunks(self, ctx, model, n_chunks: cutlass.Constexpr, direct: cutlass.Constexpr = False):
        """Reduce `n_chunks` staged chunks into this warp's 16x8 accumulators."""
        warp, lane = ctx.warp, ctx.lane
        g = lane // 4
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        if cutlass.const_expr(direct):
            mbarrier_wait(ctx.sem(SEM_INPUT),0)
        for c in cutlass.range_constexpr(n_chunks):
            bank = c & 1
            wb = MV_W0 if bank == 0 else MV_W1
            ab = MV_A0 if bank == 0 else MV_A1
            mbarrier_wait(ctx.sem(W_FULL0 + bank), (c // 2) & 1)
            # A bank's rows 0..7 are its first page and 8..15 its second, so the
            # mma's two A rows g and g+8 are the SAME dynamic offset in the two
            # pages -- no dynamic page id is ever needed.
            lo = lane_run32(self.bank_row(ctx, wb, g), warp, lane)
            hi = lane_run32(self.bank_row(ctx, wb + 1, g), warp, lane)
            if cutlass.const_expr(direct):
                address=model.normed[(g,None)].iterator+c*K_TILE+warp*WARP_K+(lane%4)*8
                x=dense_lane_run(address)
            else:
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
    def consume_simt(self, ctx, n_chunks: cutlass.Constexpr, lanes: cutlass.Constexpr, acc: cute.Tensor):
        # Match the observed HF GEMV FMA/reduction order with shared tiles:
        # All body GEMVs use16 lanes for the observed Qwen1.7 HF geometry.
        warp, lane = ctx.warp, ctx.lane
        col, pair = lane % lanes, lane // lanes
        for r in cutlass.range_constexpr(8):
            acc[r] = Float32(0.0)
        # Pair loop keeps the two page IDs compile-time constants without
        # cloning the SIMT FMA body5/8/19 times; the last bank is guarded. Arithmetic/chunk order is fixed.
        for pair_index in range((n_chunks + 1) // 2):
            for bank in cutlass.range_constexpr(2):
                c = pair_index * 2 + bank
                if c < n_chunks:
                    wb = MV_W0 if bank == 0 else MV_W1
                    ab = MV_A0 if bank == 0 else MV_A1
                    mbarrier_wait(ctx.sem(W_FULL0 + bank), (c // 2) & 1)
                    wp = self.bank_row(ctx, wb, warp % 8)
                    if warp >= 8:
                        wp = self.bank_row(ctx, wb + 1, warp % 8)
                    w = cute.make_tensor(wp, cute.make_layout(K_TILE))
                    x = ctx.page_tensor(ab, BFloat16, cute.make_layout(BATCH * K_TILE))
                    for j in cutlass.range_constexpr(K_TILE // lanes):
                        k = col + lanes * j
                        weight = w[k].to(Float32)
                        for r in cutlass.range_constexpr(BATCH * lanes // 32):
                            value = x[(pair + (32 // lanes) * r) * K_TILE + k].to(Float32)
                            acc[r] = cute.math.fma(weight, value, acc[r])
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbarrier_arrive(ctx.sem(W_FREE0 + bank))
        for shift in cutlass.range_constexpr(4 if lanes == 16 else 5):
            offset = (lanes // 2) >> shift
            for r in cutlass.range_constexpr(BATCH * lanes // 32):
                acc[r] = acc[r] + cute.arch.shuffle_sync_down(acc[r], offset)

    @cute.jit
    def matvec_simt_consumer(self, ctx, model):
        d, warp, lane, op = self.dims, ctx.warp, ctx.lane, ctx.opcode
        acc = cute.make_rmem_tensor((8,), Float32)
        if op == OP_DOWN:
            self.consume_simt(ctx, d.inter // K_TILE, 16, acc)
        elif op == OP_OPROJ:
            self.consume_simt(ctx, d.q_dim // K_TILE, 16, acc)
        elif op == OP_UPGATE:
            self.consume_simt(ctx, d.hidden // K_TILE, 16, acc)
        else:
            self.consume_simt(ctx, d.hidden // K_TILE, 16, acc)
        mark(ctx, CONSUMER_READY_BASE + warp)
        cute.arch.sync_warp()
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        red = ctx.page_tensor(MV_RED, Float32, cute.make_layout(ROWS * BATCH))
        if lane % 16 == 0:
            for r in cutlass.range_constexpr(4):
                red[warp * BATCH + lane // 16 + 2 * r] = acc[r]
        consumer_sync(ctx)
        if warp < REDUCE_WARPS:
            tid = warp * 32 + lane
            out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                                   cute.make_layout(ROWS * BATCH))
            if op == OP_UPGATE:
                if tid < UPGATE_ROWS * BATCH:
                    gate, up = round_bf16(red[tid]), round_bf16(red[tid + UPGATE_ROWS * BATCH])
                    silu = round_bf16(gate / (Float32(1.0) + cute.math.exp(-gate)))
                    out[tid] = round_bf16(silu * up)
            else:
                out[tid] = round_bf16(red[tid])
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def matvec_consumer(self, ctx, model):
        op = ctx.opcode
        # The first four layers use the HF dot order near BF16 midpoints.
        # Split-K Down tasks emit FP32 partials and take the tensor path.
        if op == OP_UPGATE or (op == OP_DOWN and ctx.inst(W_START) < 114 and ctx.inst(W_LAYER) < 4):
            self.matvec_refined_consumer(ctx,model)
        else:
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
            c0, c1, c2, c3 = self.consume_chunks(ctx,model, d.q_dim // K_TILE)
        elif op == OP_DOWN:
            if ctx.inst(W_START)>=114:
                c0,c1,c2,c3=self.consume_chunks(ctx,model,2)
            else:
                c0,c1,c2,c3=self.consume_chunks(ctx,model,d.inter//K_TILE)
        else:
            c0, c1, c2, c3 = self.consume_chunks(ctx,model, d.hidden // K_TILE,True)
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
                val=sum_partials(red,cw,tid)
                if op==OP_DOWN and ctx.inst(W_START)>=114:
                    out[tid]=val
                else:
                    out[tid]=round_bf16(val)
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def matvec_storer(self, ctx, model):
        """Own the partial page and all releases; write outputs; publish counters."""
        op, lane = ctx.opcode, ctx.lane
        for lid in cutlass.range_constexpr(MV_UNUSED[0], MV_UNUSED[-1] + 1):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        page_wait(ctx, MV_RED, STORER)
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        for lid in cutlass.range_constexpr(MV_W0, MV_A1 + 1):
            page_release(ctx, lid, STORER)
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
        elif op==OP_DOWN and tile>=114:
            row=4*(lane%4)
            part=ctx.inst(16)
            for j in cutlass.range_constexpr(4):
                model.tail_sums[tile-114,part,b,row+j]=out[(row+j)*BATCH+b]
            cute.arch.sync_warp()
            elected=Int32(0)
            if lane==0:
                elected=arrive_last(model.bar,ctx.inst(W_SIG_BASE),6)
            elected=cute.arch.shuffle_sync(elected,0)
            if elected==1:
                residual=cute.make_tensor(ctx.scratch_ptr(BFloat16)+SCRATCH_RESIDUAL//2,cute.make_layout(ROWS*BATCH))
                for j in cutlass.range_constexpr(4):
                    total=Float32(0)
                    for k in cutlass.range_constexpr(6):
                        total=total+model.tail_sums[tile-114,k,b,row+j]
                    model.hidden[b,tile*ROWS+row+j]=(round_bf16(total)+residual[b*ROWS+row+j].to(Float32)).to(BFloat16)
                cute.arch.sync_warp()
                if lane==0:signal_add(model.bar,ctx.inst(18))
        elif op == OP_OPROJ or op == OP_DOWN:
            # Lane = (request lane // 4, rows 4 * (lane % 4) .. + 3). No split-K:
            # the residual add lands straight in `hidden`.
            r0 = 4 * (lane % 4)
            residual = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2,
                                        cute.make_layout(BATCH * ROWS))
            for j in cutlass.range_constexpr(4):
                model.hidden[(b, tile * ROWS + r0 + j)] = (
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
            if op!=OP_DOWN or tile<114:
                signal_tile(ctx,model.bar,tile)
        if ctx.inst(W_SIG_BASE) >= 0:
            mark(ctx, SIGNAL)
        mark(ctx, STORE_END)


    @cute.jit
    def refine_pair(self, ctx, weights, inputs, out, width: cutlass.Constexpr):
        warp, lane = ctx.warp, ctx.lane
        col, half = lane % 16, lane // 16
        # Ballot each of the eight output flags once, then recompute pairs.
        v = out[warp * BATCH + lane % 8]
        abs_tol = Float32(6.666666666666667e-7)
        rel_tol = Float32(1.3333333333333334e-7)
        if ctx.opcode == OP_DOWN:
            abs_tol = Float32(3.3333333333333335e-7)
            rel_tol = Float32(6.666666666666667e-8)
        uncertain = cute.math.abs(v - bf16_midpoint(v)) <= abs_tol + cute.math.abs(v) * rel_tol
        pending = cute.arch.vote_ballot_sync((lane < 8) & uncertain)
        if lane < 8:
            out[warp * BATCH + lane] = round_bf16(v)
        cute.arch.sync_warp()
        while pending != 0:
            first = Int32(cute.arch.bfind(pending))
            pending = pending & ~(Int32(1) << first)
            second = first
            if pending != 0:
                second = Int32(cute.arch.bfind(pending))
                pending = pending & ~(Int32(1) << second)
            request = first
            if half != 0: request = second
            value = Float32(0)
            for group in range(width // 256):
                for j in cutlass.range_constexpr(16):
                    k = col + 16*(group*16+j)
                    value = cute.math.fma(weights[k].to(Float32), inputs[request,k].to(Float32), value)
            for shift in cutlass.range_constexpr(4):
                value = value + cute.arch.shuffle_sync_down(value,8 >> shift)
            if col == 0 and (half == 0 or second != first):
                out[warp * BATCH + request] = round_bf16(value)

    @cute.jit
    def matvec_refined_consumer(self, ctx, model):
        d, warp, lane, op = self.dims, ctx.warp, ctx.lane, ctx.opcode
        c0=Float32(0);c1=Float32(0);c2=Float32(0);c3=Float32(0)
        if op == OP_DOWN:
            c0,c1,c2,c3 = self.consume_chunks(ctx,model,d.inter // K_TILE)
        else:
            c0,c1,c2,c3 = self.consume_chunks(ctx,model,d.hidden // K_TILE,True)
        mark(ctx,CONSUMER_READY_BASE+warp)
        cute.arch.sync_warp()
        if lane == 0: mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mbarrier_wait(ctx.sem(SEM_OUTPUT_READY),0)
        red = ctx.page_tensor(MV_RED,Float32,cute.make_layout(16 * ROWS * BATCH))
        store_partials(red,warp,c0,c1,c2,c3,lane)
        consumer_sync(ctx)
        out = cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(ROWS * BATCH))
        if warp < REDUCE_WARPS:
            tid = warp*32+lane
            out[tid] = sum_partials(red,16,tid)
        consumer_sync(ctx)
        layer,tile = ctx.inst(W_LAYER),ctx.inst(W_START)
        if op == OP_QKV:
            weights = model.w_qkv[layer,tile*ROWS+warp,None]
            self.refine_pair(ctx,weights,model.normed,out,d.hidden)
        elif op == OP_UPGATE:
            row = (warp//8)*d.inter+tile*UPGATE_ROWS+warp%8
            weights = model.w_gu[layer,row,None]
            self.refine_pair(ctx,weights,model.normed,out,d.hidden)
        else:
            weights = model.w_down[layer,tile*ROWS+warp,None]
            self.refine_pair(ctx,weights,model.silu_out,out,d.inter)
        consumer_sync(ctx)
        if warp < REDUCE_WARPS:
            tid = warp*32+lane
            if op == OP_UPGATE:
                if tid < UPGATE_ROWS*BATCH:
                    gate,up = out[tid],out[tid+UPGATE_ROWS*BATCH]
                    silu = round_bf16(gate / (Float32(1.0)+cute.math.exp(-gate)))
                    out[tid] = round_bf16(silu*up)
            cute.arch.sync_warp()
            if lane == 0: mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
