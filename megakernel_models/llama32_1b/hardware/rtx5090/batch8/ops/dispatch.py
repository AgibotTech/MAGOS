"""Llama-3.2-1B batch8 roles: tensor-core split-K matvec, embedding norm stats; attention delegates.

Matvec logical pages: 0..7 the 32 weight rows (four K=1024 rows per page),
8..9 the eight requests' K=1024 activation slice, 10 the sixteen consumer
warps' 16x8 fp32 partials. Normalising ops (QKV/UpGate/LM) first receive the
site's per-tile sums of squares (2 KiB) in page 10; warps 0..7 turn them into
their request's rstd and normalise that request's slice in place before any
partial is written. Norm weights, the O/Down residual rows and the reduced
32x8 chunk partial live in the slot scratch.

Consumer warp w owns rows [16 (w // 8), +16) of the tile and K [128 (w % 8), +128).
Every op is split-K: the storer writes the chunk's fp32 partial, and the last
arriving chunk of the tile sums all chunk partials in chunk order and writes the
op's output. O/Down additionally write each request's sum of squares of the 32
new hidden rows for the next normalisation site.
"""
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.sync import arrive_last, signal_tile, wait_header
from ..instructions import (
    BATCH, K_TILE, ROWS, UPGATE_ROWS, MATVEC_OPS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_NORMST, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_CHUNK, W_LAYER, W_N_CHUNKS, W_RED_BASE, W_START, chunks, partial_stride,
)
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_CONST, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE, SEM_WREAD,
    MATVEC_SEMAPHORES, ATTENTION_SEMAPHORES,
    KV_FREE0, KV_FREE1, SCORE_READY0, SCORE_READY1,
    MV_WEIGHT, MV_ACT, MV_RED, MV_PAGES,
    SCRATCH_STATS, SCRATCH_OUT, SCRATCH_RESIDUAL,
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
def lane_run128(row: cute.Pointer, warp, lane, group_warps: cutlass.Constexpr):
    t = lane % 4
    pieces = []
    for j in cutlass.range_constexpr(4):
        address = row + (128 * (warp % group_warps) + 8 * (4 * j + t))
        pointer = cute.make_ptr(Uint32, address.toint(), cute.AddressSpace.smem, assumed_align=16)
        source = cute.make_tensor(pointer, cute.make_layout(4))
        words = cute.make_fragment_like(source)
        cute.autovec_copy(source, words)
        pieces.append(words)
    return pieces


@cute.jit
def mma_slice128(lo, hi, x):
    c0 = Float32(0.0)
    c1 = Float32(0.0)
    c2 = Float32(0.0)
    c3 = Float32(0.0)
    for s in cutlass.range_constexpr(8):
        j = s // 2
        w = 2 * (s % 2)
        c0, c1, c2, c3 = mma_16816(
            lo[j][w], hi[j][w], lo[j][w + 1], hi[j][w + 1], x[j][w], x[j][w + 1], c0, c1, c2, c3
        )
    return c0, c1, c2, c3


@cute.jit
def sum_group(red: cute.Tensor, group, index, group_warps: cutlass.Constexpr):
    acc = Float32(0.0)
    for w in cutlass.range_constexpr(group_warps):
        acc = acc + red[(group * group_warps + w) * (MMA_M * BATCH) + index]
    return acc


# Fine-timing words of the split-K storer epilogue (storer lane 0).
SK_PARTIAL_STORED, SK_ARRIVED, SK_READ_BACK, SK_FINISHED = 112, 113, 114, 115

REDUCE_WARPS = ROWS * BATCH // 32   # warps that sum the 32x8 tile: one element per thread
LANE_ROWS = ROWS // 4               # storer: each lane owns 8 rows of one request


GROUP_WARPS = 8
WARP_K = 128


class RoleOps(AttentionRoles):
    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        cw = cfg.consumer_warps
        assert cw == 16 and cfg.num_pages == MV_PAGES and cfg.page_bytes == 8192
        assert cfg.scratch_bytes == 4096 and cfg.max_dynamic_semaphores >= ATTENTION_SEMAPHORES
        assert WARP_K * GROUP_WARPS == K_TILE and 2 * GROUP_WARPS == cw and 2 * MMA_M == ROWS
        assert 4 * K_TILE * 2 == cfg.page_bytes                 # four K-tile rows per page
        assert ROWS * K_TILE * 2 == (MV_ACT - MV_WEIGHT) * cfg.page_bytes
        assert BATCH * K_TILE * 2 == (MV_RED - MV_ACT) * cfg.page_bytes
        assert cw * MMA_M * BATCH * 4 == cfg.page_bytes         # split-K partials, one page
        assert dims.hidden // ROWS == 64                        # norm stats: two entries per lane
        assert (dims.hidden // ROWS) * BATCH * 4 <= cfg.page_bytes
        assert UPGATE_ROWS * 2 == ROWS and REDUCE_WARPS == 8 and LANE_ROWS == 8
        assert SCRATCH_STATS + (dims.hidden // ROWS) * BATCH * 4 <= SCRATCH_OUT
        assert SCRATCH_RESIDUAL + BATCH * ROWS * 2 <= SCRATCH_OUT
        assert SCRATCH_OUT + ROWS * BATCH * 4 <= cfg.scratch_bytes - 4
        assert K_TILE % (32 * 8) == 0
        self.n_chunks = {op: chunks(dims, op) for op in MATVEC_OPS}
        self.stats_floats = (dims.hidden // ROWS) * BATCH
        self.init_attention(cfg, dims)

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Previous instruction's actual release order (see the storers)."""
        lid = Int32(rank)
        if ctx.opcode == OP_ATTN:
            # Unused 7..10 first; then KV banks 0..3 and RoPE 4; P.V partials 6; raw Q/K/V 5.
            if rank < 4:
                lid = rank + 7
            elif rank < 9:
                lid = rank - 4
            elif rank == 9:
                lid = Int32(6)
            else:
                lid = Int32(5)
        # Matvec: weights 0..7 once read into registers, activations 8..9, then partials 10.
        # NORMST releases every page at once, in logical order.
        return lid

    @cute.jit
    def init_semaphores_parallel(self, ctx, model):
        """Lane i initialises semaphore i; the count is uniform across lanes."""
        cw = self.cfg.consumer_warps
        op, lane = ctx.opcode, ctx.lane
        count = Int32(MATVEC_SEMAPHORES)
        if op == OP_ATTN:
            count = Int32(ATTENTION_SEMAPHORES)
        arrivals = Int32(1)
        if lane == SEM_PARTIAL or lane == SEM_WREAD:
            arrivals = Int32(cw)
        elif lane == SEM_ACT:
            if op != OP_ATTN and op != OP_NORMST:
                arrivals = Int32(BATCH)
        elif lane == SEM_DONE:
            arrivals = Int32(cw)
            if op != OP_ATTN and op != OP_NORMST:
                arrivals = Int32(REDUCE_WARPS)
        elif lane == KV_FREE0 or lane == KV_FREE1 or lane == SCORE_READY0 or lane == SCORE_READY1:
            arrivals = Int32(cw)
        if lane < count:
            cute.arch.mbarrier_init(ctx.sem(lane), arrivals)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_dependent_loader(ctx, model)
        elif ctx.opcode == OP_NORMST:
            mark(ctx, LOADER_COPY_BEGIN)
            mark(ctx, LOADER_COPY_END)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_NORMST:
            mark(ctx, IMMUTABLE_BEGIN)
            mark(ctx, IMMUTABLE_END)
        else:
            self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_consumer(ctx, model)
        elif ctx.opcode == OP_NORMST:
            self.normst_consumer(ctx, model)
        else:
            self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_storer(ctx, model)
        elif ctx.opcode == OP_NORMST:
            self.normst_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)

    # ---- layer-0 norm statistics ---------------------------------------- #
    @cute.jit
    def tile_square_sum(self, row: cute.Pointer):
        """Sum of squares of eight consecutive BF16 (16 B aligned) in index order."""
        ptr = cute.make_ptr(BFloat16, row.toint(), cute.AddressSpace.gmem, assumed_align=16)
        src = cute.make_tensor(ptr, cute.make_layout(LANE_ROWS))
        vals = cute.make_fragment_like(src)
        cute.autovec_copy(src, vals)
        s = Float32(0.0)
        for j in cutlass.range_constexpr(LANE_ROWS):
            v = vals[j].to(Float32)
            s = s + v * v
        return s

    @cute.jit
    def normst_consumer(self, ctx, model):
        """Thread (tile, request, quarter): the same grouping as the O/Down epilogue."""
        d, warp, lane = self.dims, ctx.warp, ctx.lane
        # 512 threads = 64 tiles x 8 requests; each thread sums its tile's four
        # eight-row runs exactly as four storer lanes would, then adds them as
        # (s0 + s1) + (s2 + s3).
        tid = warp * 32 + lane
        tile = tid // BATCH
        b = tid % BATCH
        base = model.hidden.iterator + b * d.hidden + tile * ROWS
        s0 = self.tile_square_sum(base)
        s1 = self.tile_square_sum(base + LANE_ROWS)
        s2 = self.tile_square_sum(base + 2 * LANE_ROWS)
        s3 = self.tile_square_sum(base + 3 * LANE_ROWS)
        model.norm_stats[(0, tile, b)] = (s0 + s1) + (s2 + s3)
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def normst_storer(self, ctx, model):
        for lid in cutlass.range_constexpr(MV_PAGES):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        mark(ctx, STORE_BEGIN)
        if ctx.lane == 0:
            signal_tile(ctx, model.bar, 0)
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)

    # ---- matvec ---------------------------------------------------------- #
    @cute.jit
    def row_ptr(self, ctx, first: cutlass.Constexpr, row):
        """128B-aligned SMEM start of K=1024 BF16 row `row` of a four-rows-per-page block."""
        address = ctx.page_ptr(first + row // 4, BFloat16) + (row % 4) * K_TILE
        return cute.make_ptr(BFloat16, address.toint(), cute.AddressSpace.smem, assumed_align=128)

    @cute.jit
    def matvec_dependent_loader(self, ctx, model):
        """Dependent activation slice, O/Down residual rows, norm-site statistics."""
        d, op, lane = self.dims, ctx.opcode, ctx.lane
        layer, tile, chunk = ctx.inst(W_LAYER), ctx.inst(W_START), ctx.inst(W_CHUNK)
        residual = op == OP_OPROJ or op == OP_DOWN
        has_norm = op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD
        wait_header(ctx, model.bar)
        page_wait(ctx, MV_ACT, LOADER)
        page_wait(ctx, MV_ACT + 1, LOADER)
        fence_proxy_async()
        mark(ctx, LOADER_COPY_BEGIN)
        if lane == 0:
            nbytes = Int32(BATCH * K_TILE * 2)
            if residual:
                nbytes = nbytes + BATCH * ROWS * 2
            if has_norm:
                nbytes = nbytes + self.stats_floats * 4
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), nbytes)
        cute.arch.sync_warp()
        # Every issuing lane orders the acquired producer data before its own async reads.
        fence_dependency_global()
        if lane < BATCH:
            b = lane
            dst = self.row_ptr(ctx, MV_ACT, b)
            if op == OP_OPROJ:
                bulk_g2s(dst, model.attn_out.iterator + b * d.q_dim + chunk * K_TILE,
                         K_TILE * 2, ctx.sem(SEM_INPUT))
            elif op == OP_DOWN:
                bulk_g2s(dst, model.silu_out.iterator + b * d.inter + chunk * K_TILE,
                         K_TILE * 2, ctx.sem(SEM_INPUT))
            else:
                bulk_g2s(dst, model.hidden.iterator + b * d.hidden + chunk * K_TILE,
                         K_TILE * 2, ctx.sem(SEM_INPUT))
            if residual:
                bulk_g2s(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2 + b * ROWS,
                         model.hidden.iterator + b * d.hidden + tile * ROWS,
                         ROWS * 2, ctx.sem(SEM_INPUT))
        elif lane == BATCH:
            if has_norm:
                # Norm-site statistics travel with the activations into slot scratch.
                site = 2 * layer
                if op == OP_UPGATE:
                    site = 2 * layer + 1
                bulk_g2s(ctx.scratch_ptr(Float32) + SCRATCH_STATS // 4,
                         model.norm_stats[(site, None, None)].iterator,
                         self.stats_floats * 4, ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        """Immutable norm-weight slice and the 32-row weight tile; no activation dependency."""
        d, op = self.dims, ctx.opcode
        layer, tile, chunk = ctx.inst(W_LAYER), ctx.inst(W_START), ctx.inst(W_CHUNK)
        mark(ctx, IMMUTABLE_BEGIN)
        fence_proxy_async()
        if ctx.lane == 0:
            # Register the whole tile before any page copy can complete.
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT), ROWS * K_TILE * 2)
        cute.arch.sync_warp()
        for p in cutlass.range_constexpr((MV_ACT - MV_WEIGHT)):
            page_wait(ctx, MV_WEIGHT + p, LAUNCHER)
            fence_proxy_async()
            if ctx.lane < 4:
                r = 4 * p + ctx.lane
                dst = self.row_ptr(ctx, MV_WEIGHT, r)
                if op == OP_QKV:
                    bulk_g2s(dst, model.w_qkv[(layer, tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_OPROJ:
                    bulk_g2s(dst, model.w_o[(layer, tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_UPGATE:
                    # Rows 0..15 gate, 16..31 up of the same sixteen intermediate rows.
                    gate_or_up = (r // UPGATE_ROWS) * d.inter + tile * UPGATE_ROWS + r % UPGATE_ROWS
                    bulk_g2s(dst, model.w_gu[(layer, gate_or_up, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                elif op == OP_DOWN:
                    bulk_g2s(dst, model.w_down[(layer, tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
                else:
                    bulk_g2s(dst, model.w_lm[(tile * ROWS + r, None)].iterator + chunk * K_TILE,
                             K_TILE * 2, ctx.sem(SEM_WEIGHT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def normalise_slice(self, ctx, model, b, lane):
        """WHOLE WARP b: x = bf16(w * bf16(x * rstd)) for request b's K slice.

        The immutable norm-weight slice is read from GMEM into registers before
        the dependency wait; rstd comes from the site's 64 per-tile sums of
        squares, which arrive in slot scratch with the activations.
        """
        d, op = self.dims, ctx.opcode
        layer, chunk = ctx.inst(W_LAYER), ctx.inst(W_CHUNK)
        addr = (model.ln_final.iterator + chunk * K_TILE).toint()
        if op == OP_QKV:
            addr = (model.ln_attn[(layer, None)].iterator + chunk * K_TILE).toint()
        elif op == OP_UPGATE:
            addr = (model.ln_mlp[(layer, None)].iterator + chunk * K_TILE).toint()
        w = cute.make_tensor(cute.make_ptr(BFloat16, addr, cute.AddressSpace.gmem, assumed_align=16),
                             cute.make_layout(K_TILE))
        n = K_TILE // (32 * 8)
        ws = load_vecs(w, n, lane)
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        stats = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_STATS // 4,
                                 cute.make_layout(self.stats_floats))
        ss = stats[lane * BATCH + b] + stats[(lane + 32) * BATCH + b]
        ss = cute.arch.warp_reduction_sum(ss)
        rstd = cute.math.rsqrt(ss / d.hidden + d.eps)
        x = cute.make_tensor(self.row_ptr(ctx, MV_ACT, b), cute.make_layout(K_TILE))
        xs = load_vecs(x, n, lane)
        ys = []
        for j in cutlass.range_constexpr(n):
            normed = (xs[j].load().to(Float32) * rstd).to(BFloat16).to(Float32)
            ys.append((ws[j].load().to(Float32) * normed).to(BFloat16))
        store_vecs(ys, x, lane)

    @cute.jit
    def matvec_consumer(self, ctx, model):
        """Optional per-request normalisation, split-K mma, fixed-order group reduction."""
        cw, op = self.cfg.consumer_warps, ctx.opcode
        warp, lane = ctx.warp, ctx.lane
        has_norm = op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD
        # Weight fragments first: the eight weight pages return to the next
        # instruction as soon as the tile lands, even while this instruction
        # still waits for its dependent activations.
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        g = lane // 4
        group = warp // GROUP_WARPS
        lo = lane_run128(self.row_ptr(ctx, MV_WEIGHT, MMA_M * group + g), warp, lane, GROUP_WARPS)
        hi = lane_run128(self.row_ptr(ctx, MV_WEIGHT, MMA_M * group + g + 8), warp, lane, GROUP_WARPS)
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_WREAD))
        if has_norm:
            if warp < BATCH:
                self.normalise_slice(ctx, model, warp, lane)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
            cute.arch.mbarrier_wait(ctx.sem(SEM_ACT), 0)
        else:
            cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        x = lane_run128(self.row_ptr(ctx, MV_ACT, g), warp, lane, GROUP_WARPS)
        # Every lane's activation reads precede the one warp arrival.
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        c0, c1, c2, c3 = mma_slice128(lo, hi, x)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        red = ctx.page_tensor(MV_RED, Float32, cute.make_layout(cw * MMA_M * BATCH))
        store_partials(red, warp, c0, c1, c2, c3, lane)
        consumer_sync(ctx)
        if warp < REDUCE_WARPS:
            tid = warp * 32 + lane
            r = tid // BATCH
            b = tid % BATCH
            out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                                   cute.make_layout(ROWS * BATCH))
            out[tid] = sum_group(red, r // MMA_M, (r % MMA_M) * BATCH + b, GROUP_WARPS)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)

    @cute.jit
    def run4(self, part: cute.Tensor, chunk, b, col):
        """Four consecutive fp32 partials of one request (16 B aligned)."""
        base = part[(chunk, b, None)].iterator + col
        ptr = cute.make_ptr(Float32, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
        return cute.make_tensor(ptr, cute.make_layout(4))

    @cute.jit
    def lane_rows(self, op: cutlass.Constexpr, q):
        """Tile rows of this lane's two 4-element runs (UpGate: gate 4q.., up 16+4q..)."""
        row0 = LANE_ROWS * q
        row1 = LANE_ROWS * q + 4
        if cutlass.const_expr(op == OP_UPGATE):
            row0 = 4 * q
            row1 = UPGATE_ROWS + 4 * q
        return row0, row1

    @cute.jit
    def split_store(self, ctx, model, op: cutlass.Constexpr, part: cute.Tensor):
        """Write this chunk's partial; the last arriving chunk finishes the tile."""
        d, lane = self.dims, ctx.lane
        layer, tile, chunk = ctx.inst(W_LAYER), ctx.inst(W_START), ctx.inst(W_CHUNK)
        nch = self.n_chunks[op]
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(ROWS * BATCH))
        b = lane // 4
        q = lane % 4
        row0, row1 = self.lane_rows(op, q)
        col0 = tile * ROWS + row0
        col1 = tile * ROWS + row1
        mine0 = cute.make_rmem_tensor((4,), Float32)
        mine1 = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            mine0[j] = out[(row0 + j) * BATCH + b]
            mine1[j] = out[(row1 + j) * BATCH + b]
        cute.autovec_copy(mine0, self.run4(part, chunk, b, col0))
        cute.autovec_copy(mine1, self.run4(part, chunk, b, col1))
        cute.arch.sync_warp()
        mark(ctx, SK_PARTIAL_STORED)
        last = Int32(0)
        if lane == 0:
            last = arrive_last(model.bar, ctx.inst(W_RED_BASE) + tile, nch)
        last = cute.arch.shuffle_sync(last, 0)
        cute.arch.sync_warp()
        mark(ctx, SK_ARRIVED)
        if last == 1:
            acc0 = cute.make_rmem_tensor((4,), Float32)
            acc1 = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                acc0[j] = Float32(0.0)
                acc1[j] = Float32(0.0)
            # Issue every chunk's loads before summing, then add in chunk order.
            runs0 = []
            runs1 = []
            for c in cutlass.range_constexpr(nch):
                r0 = cute.make_rmem_tensor((4,), Float32)
                r1 = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(self.run4(part, c, b, col0), r0)
                cute.autovec_copy(self.run4(part, c, b, col1), r1)
                runs0.append(r0)
                runs1.append(r1)
            for c in cutlass.range_constexpr(nch):
                for j in cutlass.range_constexpr(4):
                    acc0[j] = acc0[j] + runs0[c][j]
                    acc1[j] = acc1[j] + runs1[c][j]
            mark(ctx, SK_READ_BACK)
            self.finish(ctx, model, op, layer, tile, b, q, acc0, acc1)
            cute.arch.sync_warp()
            mark(ctx, SK_FINISHED)
            if lane == 0:
                signal_tile(ctx, model.bar, tile)
            mark(ctx, SIGNAL)

    @cute.jit
    def chunk_publish(self, ctx, model, part: cute.Tensor):
        """QKV: write this chunk's fp32 partial and publish it. Attention sums the
        chunk partials itself (same order and rounding as a split-K finisher), so
        no arrive_last / read-back / finish round trip sits on the layer's chain."""
        lane = ctx.lane
        tile, chunk = ctx.inst(W_START), ctx.inst(W_CHUNK)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(ROWS * BATCH))
        b = lane // 4
        q = lane % 4
        row0, row1 = self.lane_rows(OP_QKV, q)
        mine0 = cute.make_rmem_tensor((4,), Float32)
        mine1 = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            mine0[j] = out[(row0 + j) * BATCH + b]
            mine1[j] = out[(row1 + j) * BATCH + b]
        cute.autovec_copy(mine0, self.run4(part, chunk, b, tile * ROWS + row0))
        cute.autovec_copy(mine1, self.run4(part, chunk, b, tile * ROWS + row1))
        cute.arch.sync_warp()
        mark(ctx, SK_PARTIAL_STORED)
        if lane == 0:
            signal_tile(ctx, model.bar, tile)
        mark(ctx, SIGNAL)

    @cute.jit
    def finish(self, ctx, model, op: cutlass.Constexpr, layer, tile, b, q, acc0, acc1):
        """Op epilogue of one lane: rows 8q..8q+7 (UpGate: 4q..4q+3) of request b."""
        d, lane = self.dims, ctx.lane
        if cutlass.const_expr(op == OP_QKV):
            vals = cute.make_rmem_tensor((LANE_ROWS,), BFloat16)
            for j in cutlass.range_constexpr(4):
                vals[j] = acc0[j].to(BFloat16)
                vals[4 + j] = acc1[j].to(BFloat16)
            base = model.qkv_out[(b, None)].iterator + tile * ROWS + LANE_ROWS * q
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(LANE_ROWS)))
        elif cutlass.const_expr(op == OP_LMHEAD):
            vals = cute.make_rmem_tensor((LANE_ROWS,), Float32)
            for j in cutlass.range_constexpr(4):
                vals[j] = round_bf16(acc0[j])
                vals[4 + j] = round_bf16(acc1[j])
            base = model.logits[(b, None)].iterator + tile * ROWS + LANE_ROWS * q
            ptr = cute.make_ptr(Float32, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(LANE_ROWS)))
        elif cutlass.const_expr(op == OP_UPGATE):
            vals = cute.make_rmem_tensor((4,), BFloat16)
            for j in cutlass.range_constexpr(4):
                gate = round_bf16(acc0[j])
                up = round_bf16(acc1[j])
                silu = round_bf16(gate / (Float32(1.0) + cute.math.exp(-gate)))
                vals[j] = (silu * up).to(BFloat16)
            base = model.silu_out[(b, None)].iterator + tile * UPGATE_ROWS + 4 * q
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=8)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(4)))
        else:
            # O / Down: new residual rows, and their sum of squares for the next norm site.
            residual = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2,
                                        cute.make_layout(BATCH * ROWS))
            vals = cute.make_rmem_tensor((LANE_ROWS,), BFloat16)
            s = Float32(0.0)
            for j in cutlass.range_constexpr(LANE_ROWS):
                a = acc0[j] if j < 4 else acc1[j - 4]
                v = (residual[b * ROWS + LANE_ROWS * q + j].to(Float32) + round_bf16(a)).to(BFloat16)
                vals[j] = v
                vf = v.to(Float32)
                s = s + vf * vf
            base = model.hidden[(b, None)].iterator + tile * ROWS + LANE_ROWS * q
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(LANE_ROWS)))
            s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
            s = s + cute.arch.shuffle_sync_bfly(s, offset=2)
            site = 2 * layer + 1
            if cutlass.const_expr(op == OP_DOWN):
                site = 2 * layer + 2
            if q == 0:
                model.norm_stats[(site, tile, b)] = s

    @cute.jit
    def matvec_storer(self, ctx, model):
        """Own the partial page and all releases; write the chunk partial; finish the tile."""
        op = ctx.opcode
        page_wait(ctx, MV_RED, STORER)
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_WREAD), 0)
        for lid in cutlass.range_constexpr(MV_WEIGHT, MV_ACT):
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        for lid in cutlass.range_constexpr(MV_ACT, MV_RED):
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        page_release(ctx, MV_RED, STORER)
        # The residual rows arrive in scratch with the activation transfer.
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, STORE_BEGIN)
        if op == OP_QKV:
            self.chunk_publish(ctx, model, model.qkv_part)
        elif op == OP_OPROJ:
            self.split_store(ctx, model, OP_OPROJ, model.o_part)
        elif op == OP_UPGATE:
            self.split_store(ctx, model, OP_UPGATE, model.ug_part)
        elif op == OP_DOWN:
            self.split_store(ctx, model, OP_DOWN, model.down_part)
        else:
            self.split_store(ctx, model, OP_LMHEAD, model.lm_part)
        mark(ctx, STORE_END)
