"""Batch8 roles: tensor-core matvec for QKV/O/UpGate/Down/LM; attention delegates.

Matvec logical pages: 0..3 the 16 weight rows (four K=1024 rows per page),
4..5 the eight requests' K=1024 activation slice, 6 the sixteen consumer
warps' 16x8 fp32 split-K partials, 7..10 unused. Unused pages are returned
first, so the next instruction's weights stage while this one computes. Norm
weights, O/Down residual rows and the reduced 16x8 result live in the slot
scratch. Every consumer warp owns K [64w, 64w + 64) of the whole tile.
"""
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import wait_header, arrive_last, signal_tile
from ..instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, UPGATE_ROWS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_CHUNK, W_LAYER, W_N_CHUNKS, W_RED_BASE, W_START, partial_stride,
)
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE,
    MATVEC_SEMAPHORES, ATTENTION_SEMAPHORES,
    KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1, MERGE_DECISION, MERGE_INPUT, SCORE_READY0, SCORE_READY1,
    MV_WEIGHT, MV_ACT, MV_RED, MV_UNUSED, SCRATCH_NORM, SCRATCH_OUT, SCRATCH_RESIDUAL,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release, consumer_sync,
)


VEC = 8
MMA_M = 16


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


@cute.jit
def load_vecs(vec: cute.Tensor, n: cutlass.Constexpr, lane):
    """Lane-strided 16B vectors of a 1-D bf16 tensor: vector lane + 32*j."""
    g = cute.zipped_divide(vec, (VEC,))
    frags = []
    for j in cutlass.range_constexpr(n):
        src = g[(None, lane + 32 * j)]
        f = cute.make_fragment_like(src)
        cute.autovec_copy(src, f)
        frags.append(f)
    return frags


@cute.jit
def store_vecs(vals, vec: cute.Tensor, lane):
    """Inverse of load_vecs for a list of bf16 TensorSSA values."""
    g = cute.zipped_divide(vec, (VEC,))
    for j in cutlass.range_constexpr(len(vals)):
        dst = g[(None, lane + 32 * j)]
        f = cute.make_fragment_like(dst)
        f.store(vals[j])
        cute.autovec_copy(f, dst)


@cute.jit
def stage_rms(x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, eps: cutlass.Constexpr, lane):
    """Normalize one row per warp and stage the weighted BF16 result in shared memory."""
    n = cute.size(x) // (32 * VEC)
    xs = load_vecs(x, n, lane)
    ws = load_vecs(w, n, lane)
    ss = Float32(0.0)
    for j in cutlass.range_constexpr(n):
        xf = xs[j].load().to(Float32)
        ss = ss + (xf * xf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    ss = cute.arch.warp_reduction_sum(ss)
    rstd = cute.math.rsqrt(ss / cute.size(x) + eps)
    ys = []
    for j in cutlass.range_constexpr(n):
        normed = (xs[j].load().to(Float32) * rstd).to(BFloat16).to(Float32)
        ys.append((ws[j].load().to(Float32) * normed).to(BFloat16))
    store_vecs(ys, out, lane)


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
def lane_run64(row: cute.Pointer, warp, lane):
    t = lane % 4
    address = row + (64 * warp + 16 * t)
    pointer = cute.make_ptr(Uint32, address.toint(), cute.AddressSpace.smem, assumed_align=16)
    source = cute.make_tensor(pointer, cute.make_layout(8))
    words = cute.make_fragment_like(source)
    cute.autovec_copy(source, words)
    return words


@cute.jit
def mma_slice64(lo, hi, x):
    c0 = Float32(0.0)
    c1 = Float32(0.0)
    c2 = Float32(0.0)
    c3 = Float32(0.0)
    for s in cutlass.range_constexpr(4):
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


REDUCE_WARPS = ROWS * BATCH // 32   # warps that sum the 16x8 split-K tile


WARP_K = 64


class RoleOps(AttentionRoles):
    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        cw = cfg.consumer_warps
        assert cw == 16 and cfg.num_pages == 11 and cfg.page_bytes == 8192
        assert cfg.scratch_bytes == 4096 and cfg.max_dynamic_semaphores >= ATTENTION_SEMAPHORES
        assert dims.hidden == K_TILE and WARP_K * cw == K_TILE
        assert 4 * K_TILE * 2 == cfg.page_bytes                 # four weight rows per page
        assert BATCH * K_TILE * 2 == 2 * cfg.page_bytes         # eight activation rows, two pages
        assert cw * ROWS * BATCH * 4 == cfg.page_bytes          # split-K partials, one page
        assert ROWS == 16 and UPGATE_ROWS * 2 == ROWS and REDUCE_WARPS == 4
        assert SCRATCH_NORM + K_TILE * 2 <= SCRATCH_OUT
        assert SCRATCH_RESIDUAL + BATCH * ROWS * 2 <= SCRATCH_OUT
        assert SCRATCH_OUT + ROWS * BATCH * 4 <= cfg.scratch_bytes - 4
        assert PARTITIONS <= 2 * (cfg.page_bytes // (partial_stride(dims) * 4)) and PARTITIONS <= 32

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Previous instruction's actual release order (see the storers)."""
        lid = Int32(rank)
        if ctx.opcode == OP_ATTN:
            # Unused 6..7; KV banks and constants 0..4; raw Q/K/V 5; merge input 8..9; output 10.
            if rank < 2:
                lid = rank + 6
            elif rank < 7:
                lid = rank - 2
            elif rank == 7:
                lid = Int32(5)
        else:
            # Unused 7..10; weights 0..3 and activations 4..5; split-K partials 6.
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
            cute.arch.mbarrier_init(ctx.sem(KV_FREE0), cw)
            cute.arch.mbarrier_init(ctx.sem(KV_FREE1), cw)
            cute.arch.mbarrier_init(ctx.sem(MERGE_DECISION), 1)
            cute.arch.mbarrier_init(ctx.sem(MERGE_INPUT), 1)
            cute.arch.mbarrier_init(ctx.sem(SCORE_READY0), cw)
            cute.arch.mbarrier_init(ctx.sem(SCORE_READY1), cw)
            count = Int32(ATTENTION_SEMAPHORES)
        else:
            cute.arch.mbarrier_init(ctx.sem(SEM_ACT), BATCH)
            cute.arch.mbarrier_init(ctx.sem(SEM_DONE), REDUCE_WARPS)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_dependent_loader(ctx, model)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_nondependent_loader(ctx, model)
        else:
            self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_consumer(ctx, model)
        else:
            self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)

    # ---- matvec ---------------------------------------------------------- #
    @cute.jit
    def row_ptr(self, ctx, first: cutlass.Constexpr, row):
        """128B-aligned SMEM start of K=1024 BF16 row `row` of a four-rows-per-page block."""
        address = ctx.page_ptr(first + row // 4, BFloat16) + (row % 4) * K_TILE
        return cute.make_ptr(BFloat16, address.toint(), cute.AddressSpace.smem, assumed_align=128)

    @cute.jit
    def matvec_dependent_loader(self, ctx, model):
        """Dependent activation (and O/Down residual) reads after producer publication."""
        d, op = self.dims, ctx.opcode
        tile, chunk = ctx.inst(W_START), ctx.inst(W_CHUNK)
        split = op == OP_OPROJ or op == OP_DOWN
        wait_header(ctx, model.bar)
        page_wait(ctx, MV_ACT, LOADER)
        page_wait(ctx, MV_ACT + 1, LOADER)
        fence_proxy_async()
        mark(ctx, LOADER_COPY_BEGIN)
        if ctx.lane == 0:
            fence_dependency_global()
            nbytes = Int32(BATCH * K_TILE * 2)
            if split:
                nbytes = Int32(BATCH * (K_TILE + ROWS) * 2)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), nbytes)
        cute.arch.sync_warp()
        if ctx.lane < BATCH:
            b = ctx.lane
            dst = self.row_ptr(ctx, MV_ACT, b)
            if op == OP_OPROJ:
                bulk_g2s(dst, model.attn_out.iterator + b * d.q_dim + chunk * K_TILE,
                         K_TILE * 2, ctx.sem(SEM_INPUT))
            elif op == OP_DOWN:
                bulk_g2s(dst, model.silu_out.iterator + b * d.inter + chunk * K_TILE,
                         K_TILE * 2, ctx.sem(SEM_INPUT))
            else:
                bulk_g2s(dst, model.hidden.iterator + b * d.hidden, K_TILE * 2, ctx.sem(SEM_INPUT))
            if split:
                bulk_g2s(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2 + b * ROWS,
                         model.hidden.iterator + b * d.hidden + tile * ROWS,
                         ROWS * 2, ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        """Immutable norm weights and the weight tile; no activation dependency."""
        d, op = self.dims, ctx.opcode
        layer, tile, chunk = ctx.inst(W_LAYER), ctx.inst(W_START), ctx.inst(W_CHUNK)
        has_norm = op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD
        mark(ctx, IMMUTABLE_BEGIN)
        fence_proxy_async()
        if ctx.lane == 0:
            if has_norm:
                norm = ctx.scratch_ptr(BFloat16) + SCRATCH_NORM // 2
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_CONST), K_TILE * 2)
                if op == OP_QKV:
                    bulk_g2s(norm, model.ln_attn[(layer, None)].iterator, K_TILE * 2, ctx.sem(SEM_CONST))
                elif op == OP_UPGATE:
                    bulk_g2s(norm, model.ln_mlp[(layer, None)].iterator, K_TILE * 2, ctx.sem(SEM_CONST))
                else:
                    bulk_g2s(norm, model.ln_final.iterator, K_TILE * 2, ctx.sem(SEM_CONST))
            # Register the whole tile before any page copy can complete.
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT), ROWS * K_TILE * 2)
        cute.arch.sync_warp()
        for p in cutlass.range_constexpr(4):
            page_wait(ctx, MV_WEIGHT + p, LAUNCHER)
            fence_proxy_async()
            if ctx.lane < 4:
                r = 4 * p + ctx.lane
                dst = self.row_ptr(ctx, MV_WEIGHT, r)
                if op == OP_QKV:
                    bulk_g2s(dst, model.w_qkv[(layer, tile * ROWS + r, None)].iterator,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_OPROJ:
                    bulk_g2s(dst, model.w_o[(layer, tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_UPGATE:
                    # Rows 0..7 gate, 8..15 up of the same eight intermediate rows.
                    gate_or_up = (r // UPGATE_ROWS) * d.inter + tile * UPGATE_ROWS + r % UPGATE_ROWS
                    bulk_g2s(dst, model.w_gu[(layer, gate_or_up, None)].iterator,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_DOWN:
                    bulk_g2s(dst, model.w_down[(layer, tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                else:
                    bulk_g2s(dst, model.w_lm[(tile * ROWS + r, None)].iterator,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        if has_norm:
            cute.arch.mbarrier_wait(ctx.sem(SEM_CONST), 0)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def matvec_consumer(self, ctx, model):
        """RMSNorm per request (warp b), split-K mma, fixed-order reduction, epilogue."""
        d, cw, op = self.dims, self.cfg.consumer_warps, ctx.opcode
        warp, lane = ctx.warp, ctx.lane
        has_norm = op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        if has_norm:
            if warp < BATCH:
                cute.arch.mbarrier_wait(ctx.sem(SEM_CONST), 0)
                x = cute.make_tensor(self.row_ptr(ctx, MV_ACT, warp), cute.make_layout(K_TILE))
                norm = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_NORM // 2,
                                        cute.make_layout(K_TILE))
                stage_rms(x, norm, x, d.eps, lane)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
            cute.arch.mbarrier_wait(ctx.sem(SEM_ACT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        g = lane // 4
        lo = lane_run64(self.row_ptr(ctx, MV_WEIGHT, g), warp, lane)
        hi = lane_run64(self.row_ptr(ctx, MV_WEIGHT, g + 8), warp, lane)
        x = lane_run64(self.row_ptr(ctx, MV_ACT, g), warp, lane)
        # Every lane's weight/activation reads precede the one warp arrival.
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        c0, c1, c2, c3 = mma_slice64(lo, hi, x)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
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
            elif op == OP_OPROJ or op == OP_DOWN or op == OP_LMHEAD:
                out[tid] = sum_partials(red, cw, tid)
            else:
                out[tid] = round_bf16(sum_partials(red, cw, tid))
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def part_run(self, part: cute.Tensor, chunk, b, row):
        """Four consecutive fp32 split-K partials of one request (16 B aligned)."""
        base = part[(chunk, b, None)].iterator + row
        ptr = cute.make_ptr(Float32, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
        return cute.make_tensor(ptr, cute.make_layout(4))

    @cute.jit
    def matvec_storer(self, ctx, model):
        """Own the partial page and all releases; write outputs; publish counters."""
        op, lane = ctx.opcode, ctx.lane
        for lid in cutlass.range_constexpr(MV_UNUSED[0], MV_UNUSED[-1] + 1):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        page_wait(ctx, MV_RED, STORER)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        for lid in cutlass.range_constexpr(MV_WEIGHT, MV_ACT + 2):
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        page_release(ctx, MV_RED, STORER)
        # The residual rows arrive in scratch with the activation transfer.
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(ROWS * BATCH))
        tile = ctx.inst(W_START)
        if op == OP_UPGATE:
            # Lane = (request lane // 4, rows 2 * (lane % 4) .. + 1) of the eight rows.
            b = lane // 4
            r0 = 2 * (lane % 4)
            mine = cute.make_rmem_tensor((2,), BFloat16)
            for j in cutlass.range_constexpr(2):
                mine[j] = out[(r0 + j) * BATCH + b].to(BFloat16)
            base = model.silu_out[(b, None)].iterator + tile * UPGATE_ROWS + r0
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=4)
            cute.autovec_copy(mine, cute.make_tensor(ptr, cute.make_layout(2)))
            cute.arch.sync_warp()
            if lane == 0:
                signal_tile(ctx, model.bar, tile)
        elif op == OP_OPROJ or op == OP_DOWN:
            # Lane = (request lane // 4, rows 4 * (lane % 4) .. + 3): every lane owns
            # four consecutive rows of one request, one 16 B access per partial.
            chunk = ctx.inst(W_CHUNK)
            b = lane // 4
            r0 = 4 * (lane % 4)
            mine = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                mine[j] = out[(r0 + j) * BATCH + b]
            if op == OP_OPROJ:
                cute.autovec_copy(mine, self.part_run(model.o_part, chunk, b, tile * ROWS + r0))
            else:
                cute.autovec_copy(mine, self.part_run(model.down_part, chunk, b, tile * ROWS + r0))
            cute.arch.sync_warp()
            last = Int32(0)
            if lane == 0:
                last = arrive_last(model.bar, ctx.inst(W_RED_BASE) + tile, ctx.inst(W_N_CHUNKS))
            last = cute.arch.shuffle_sync(last, 0)
            cute.arch.sync_warp()
            if last == 1:
                residual = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2,
                                            cute.make_layout(BATCH * ROWS))
                acc = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    acc[j] = Float32(0.0)
                for c in range(ctx.inst(W_N_CHUNKS)):
                    # This lane's own chunk is still in registers; the rest are acquired.
                    other = cute.make_rmem_tensor((4,), Float32)
                    if op == OP_OPROJ:
                        cute.autovec_copy(self.part_run(model.o_part, c, b, tile * ROWS + r0), other)
                    else:
                        cute.autovec_copy(self.part_run(model.down_part, c, b, tile * ROWS + r0), other)
                    for j in cutlass.range_constexpr(4):
                        acc[j] = acc[j] + other[j]
                for j in cutlass.range_constexpr(4):
                    model.hidden[(b, tile * ROWS + r0 + j)] = (
                        residual[b * ROWS + r0 + j].to(Float32) + round_bf16(acc[j])).to(BFloat16)
                cute.arch.sync_warp()
                if lane == 0:
                    signal_tile(ctx, model.bar, tile)
                mark(ctx, SIGNAL)
        else:
            # Same lane ownership as the split-K partials: 4 consecutive rows of one request.
            b = lane // 4
            r0 = 4 * (lane % 4)
            if op == OP_QKV:
                mine = cute.make_rmem_tensor((4,), BFloat16)
                for j in cutlass.range_constexpr(4):
                    mine[j] = out[(r0 + j) * BATCH + b].to(BFloat16)
                base = model.qkv_out[(b, None)].iterator + tile * ROWS + r0
                ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=8)
                cute.autovec_copy(mine, cute.make_tensor(ptr, cute.make_layout(4)))
            else:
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
