"""Batch-eight dense BF16 projections and residual normalization.

Consumer warps use BF16 Tensor Core products and reduce FP32 partials
before the storer applies each projection's epilogue.
"""
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint32
from Megatemplate.instruction import W_SIG_BASE, W_SIG_DIV
from Megatemplate.sync import signal_add
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate import timing as tm
from Megatemplate.sync import signal_tile,wait_header
from ..instructions import (BATCH,ROWS,QKV_ROWS,UPGATE_ROWS,MATVEC_OPS,OP_ATTN,OP_DOWN,OP_LMHEAD,
 OP_NORMST,OP_OPROJ,OP_QKV,OP_UPGATE,W_LAYER,W_START)
from .attention import AttentionRoles
from .events import (SEM_INPUT,SEM_OUTPUT_READY,SEM_PARTIAL,SEM_ACT,SEM_DONE,SEM_DEPS,
 KV_FREE0,KV_FREE1,SCORE_READY0,SCORE_READY1,ATTENTION_SEMAPHORES,
 MV_PAGES,SCRATCH_OUT,SCRATCH_RESIDUAL,LOADER_COPY_BEGIN,LOADER_COPY_END,
 IMMUTABLE_BEGIN,IMMUTABLE_END,STORE_BEGIN,STORE_END,SIGNAL,CONSUMER_READY_BASE,
 CONSUMER_MATH_END_BASE,LOADER,LAUNCHER,STORER,mark,page_wait,page_release,consumer_sync)


@cute.jit
def rstd_4096(X: cute.Tensor, b, lane):
    """Inverse RMS for the 4096-wide Qwen3-8B hidden state."""
    vals = cute.make_rmem_tensor((16,), Float32)
    for t in cutlass.range_constexpr(16):
        ss = Float32(0)
        for j in cutlass.range_constexpr(4):
            x = X[b, (lane + 32 * t) * 4 + j].to(Float32)
            y = X[b, (lane + 32 * t + 512) * 4 + j].to(Float32)
            z = add_rn(mul_rn(x, x), mul_rn(y, y))
            ss = add_rn(ss, z)
        vals[t] = ss
    for stage in cutlass.range_constexpr(4):
        for t in cutlass.range_constexpr(8 >> stage):
            vals[t] = add_rn(vals[t], vals[t + (8 >> stage)])
    ss = vals[0]
    for stage in cutlass.range_constexpr(5):
        ss = add_rn(ss, cute.arch.shuffle_sync_down(ss, offset=1 << stage))
    ss = cute.arch.shuffle_sync(ss, 0)
    return cute.math.rsqrt(add_rn(mul_rn(ss, Float32(1 / 4096)), Float32(1e-6)))


STREAM_K=512
DEP_FULL0,IMM_FULL0,BANK_FREE0=8,10,12
LANE_ROWS=ROWS//4
RUNS=LANE_ROWS//4



MMA_M = 16


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "add.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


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
def read_words(ptr):
    src = cute.make_tensor(cute.make_ptr(Uint32, ptr.toint(), cute.AddressSpace.gmem, assumed_align=16),
                           cute.make_layout(4))
    words = cute.make_fragment_like(src)
    cute.autovec_copy(src, words)
    return words

@cute.jit
def read_shared_words(ptr):
    src = cute.make_tensor(cute.make_ptr(Uint32, ptr.toint(), cute.AddressSpace.smem, assumed_align=16),
                           cute.make_layout(4))
    words = cute.make_fragment_like(src)
    cute.autovec_copy(src, words)
    return words

class RoleOps(AttentionRoles):
    def __init__(self,cfg,dims):
        self.cfg,self.dims=cfg,dims
        assert cfg.consumer_warps==16 and cfg.num_pages==11 and cfg.page_bytes==8192
        assert cfg.scratch_bytes==4096 and cfg.max_dynamic_semaphores>=16
        assert ROWS==32 and QKV_ROWS==16 and UPGATE_ROWS==16 and BATCH==8
        assert all(x%(2*STREAM_K)==0 for x in [dims.hidden,dims.q_dim,dims.inter])
        self.stat_tiles=dims.hidden//ROWS;self.stats_floats=self.stat_tiles*BATCH
        self.init_attention(cfg,dims)

    @cute.jit
    def fixed_page_id(self, ctx, model, lid):
        # Each 16 KiB history transfer spans two adjacent physical pages.
        pid = Int32(-1)
        if lid < 8:
            pid = lid
        return pid

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Previous instruction's actual release order (see the storers)."""
        lid = Int32(rank)
        if ctx.opcode == OP_ATTN:
            # HF128 attention: historical K/V 0..7, constants 8, spare 10, raw 9.
            if rank < 9:
                lid = rank
            elif rank == 9:
                lid = Int32(10)
            else:
                lid = Int32(9)
        # Streamed matvec and NORMST release all pages in identity order.
        return lid

    @cute.jit
    def init_semaphores_parallel(self,ctx,model):
        op,lane=ctx.opcode,ctx.lane
        count=Int32(14);arrivals=Int32(1)
        if op==OP_ATTN:
            count=Int32(16)
            if lane == SEM_ACT: arrivals = Int32(5)
            if lane==SEM_PARTIAL or lane==SEM_DONE or lane==KV_FREE0 or lane==KV_FREE1 or lane==SCORE_READY0 or lane==SCORE_READY1:
                arrivals=Int32(16)
        else:
            if lane==SEM_DONE:arrivals=Int32(16)
            if lane==BANK_FREE0 or lane==BANK_FREE0+1:arrivals=Int32(8)
        if lane<count:cute.arch.mbarrier_init(ctx.sem(lane),arrivals)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN:
            self.attention_dependent_loader(ctx, model)
        elif ctx.opcode == OP_NORMST:
            wait_header(ctx, model.bar)
            mark(ctx, LOADER_COPY_BEGIN)
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DEPS))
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

    # ---- exact full-row rstd, once per residual norm site ----------------- #
    @cute.jit
    def normst_consumer(self, ctx, model):
        # Same rstd_4096 arithmetic as the parent GEMV, including its exact
        # FP32 sum tree/rsqrt. Slot-local scratch has eight disjoint writers.
        warp, lane = ctx.warp, ctx.lane
        cute.arch.mbarrier_wait(ctx.sem(SEM_DEPS), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        request = warp % BATCH
        half = warp // BATCH
        site, layer = ctx.inst(W_START), ctx.inst(W_LAYER)
        gamma = model.ln_final
        if site < 2 * self.dims.layers:
            if site % 2 == 0:
                gamma = model.ln_attn[(layer, None)]
            else:
                gamma = model.ln_mlp[(layer, None)]
        x = cute.zipped_divide(model.hidden[(request, None)], (8,))
        w = cute.zipped_divide(gamma, (8,))
        y = cute.zipped_divide(model.normalized[(request, None)], (8,))
        value = Float32(0)
        if site == 0:
            value = rstd_4096(model.hidden, request, lane)
        else:
            partial = Float32(0)
            for j in cutlass.range_constexpr(4):
                partial = partial + model.norm_stats[(site, request, lane + j * 32)]
            for j in cutlass.range_constexpr(5):
                partial = partial + cute.arch.shuffle_sync_bfly(partial, offset=1 << j)
            value = cute.math.rsqrt(partial * Float32(1 / 4096) + Float32(self.dims.eps))
        for j in cutlass.range_constexpr(8):
            vector = (warp // BATCH * 8 + j) * 32 + lane
            xs, ws, ys = x[(None, vector)], w[(None, vector)], y[(None, vector)]
            xf, wf, yf = cute.make_fragment_like(xs), cute.make_fragment_like(ws), cute.make_fragment_like(ys)
            cute.autovec_copy(xs, xf)
            cute.autovec_copy(ws, wf)
            norm = (xf.load().to(Float32) * value).to(BFloat16)
            yf.store((norm.to(Float32) * wf.load().to(Float32)).to(BFloat16))
            cute.autovec_copy(yf, ys)
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def normst_storer(self, ctx, model):
        # No norm consumer uses pages, but every page generation is returned.
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            for lid in cutlass.range_constexpr(MV_PAGES):
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        else:
            ctx.release_pages(0, MV_PAGES)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        mark(ctx, STORE_BEGIN)
        if ctx.lane == 0:
            signal_tile(ctx, model.bar, 0)
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)

    # ---- matvec ---------------------------------------------------------- #
    @cute.jit
    def wrow(self, w: cute.Tensor, layer, row, col):
        """GMEM address of w[layer, row, col] for a stacked [L, R, K] weight, in 64 bits.

        Qwen3-8B's stacked w_gu has 36 x 24576 x 4096 = 3.6e9 elements; CuTe's slice
        offset for runtime Int32 indices wraps past 2^31 (see the Qwen3-4B batch8 log).
        """
        R = Int64(cute.size(w, mode=[1]))
        K = Int64(cute.size(w, mode=[2]))
        elem = (Int64(layer) * R + Int64(row)) * K + Int64(col)
        return cute.make_ptr(BFloat16, w.iterator.toint() + elem * 2, cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def lmrow(self, w: cute.Tensor, row, col):
        K = Int64(cute.size(w, mode=[1]))
        return cute.make_ptr(BFloat16, w.iterator.toint() + (Int64(row) * K + Int64(col)) * 2,
                             cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def k_width(self,op):
        n=Int32(self.dims.hidden)
        if op==OP_OPROJ:n=Int32(self.dims.q_dim)
        elif op==OP_DOWN:n=Int32(self.dims.inter)
        return n

    @cute.jit
    def weight_ptr(self, model, op, layer, tile, row):
        ptr = self.lmrow(model.w_lm, tile * ROWS + row, 0)
        if op == OP_QKV:
            ptr = self.wrow(model.w_qkv, layer, tile * QKV_ROWS + row, 0)
        elif op == OP_OPROJ:
            ptr = self.wrow(model.w_o, layer, tile * ROWS + row, 0)
        elif op == OP_UPGATE:
            idx = tile * UPGATE_ROWS + row % UPGATE_ROWS + (row // UPGATE_ROWS) * self.dims.inter
            ptr = self.wrow(model.w_gu, layer, idx, 0)
        elif op == OP_DOWN:
            ptr = self.wrow(model.w_down, layer, tile * ROWS + row, 0)
        return ptr

    @cute.jit
    def matvec_dependent_loader(self, ctx, model):
        wait_header(ctx, model.bar)
        mark(ctx, LOADER_COPY_BEGIN)
        lane = ctx.lane
        if ctx.opcode == OP_DOWN or ctx.opcode == OP_OPROJ:
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), BATCH * ROWS * 2)
            cute.arch.sync_warp()
            if lane < BATCH:
                fence_dependency_global()
                bulk_g2s(ctx.scratch_ptr(BFloat16) + lane * ROWS,
                         model.hidden[(lane, None)].iterator + ctx.inst(W_START) * ROWS,
                         ROWS * 2, ctx.sem(SEM_INPUT))
        else:
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_INPUT))
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DEPS))
        mark(ctx, LOADER_COPY_END)

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        op, layer, tile = ctx.opcode, ctx.inst(W_LAYER), ctx.inst(W_START)
        lane = ctx.lane
        for lid in cutlass.range_constexpr(8):
            page_wait(ctx, lid, LAUNCHER)
        mark(ctx, IMMUTABLE_BEGIN)
        # One lane per dense matrix row, one 2 KiB TMA copy per lane.
        bank = lane // 16
        rows = lane
        rounds = self.k_width(op) // 1024
        if op == OP_QKV:
            rows = lane % 16
            rounds = rounds // 2
        base = self.weight_ptr(model, op, layer, tile, rows)
        dst = ctx.page_ptr(4 * bank + (lane % 16) // 4, BFloat16) + (lane % 4) * 1024
        for turn in range(rounds):
            if turn > 0:
                cute.arch.mbarrier_wait(ctx.sem(BANK_FREE0 + bank), (turn - 1) & 1)
            fence_proxy_async()
            if lane % 16 == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(IMM_FULL0 + bank), 16 * 1024 * 2)
            cute.arch.sync_warp()
            col = turn * 1024
            if op == OP_QKV:
                col = (turn * 2 + bank) * 1024
            bulk_g2s(dst, base + col, 2048, ctx.sem(IMM_FULL0 + bank), cache_policy="evict_first")
        cute.arch.mbarrier_wait(ctx.sem(IMM_FULL0 + bank), (rounds - 1) & 1)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def matvec_consumer(self, ctx, model):
        if ctx.opcode == OP_QKV:
            self.projection_tile(ctx, model, self.dims.hidden // 2048, True)
        elif ctx.opcode == OP_DOWN:
            self.projection_tile(ctx, model, self.dims.inter // 1024, False)
        else:
            self.projection_tile(ctx, model, self.dims.hidden // 1024, False)

    @cute.jit
    def projection_tile(self, ctx, model, rounds: cutlass.Constexpr, qkv: cutlass.Constexpr):
        op, warp, lane = ctx.opcode, ctx.warp, ctx.lane
        bank = warp // 8
        req = lane // 4
        col = (warp % 8) * 128 + (lane % 4) * 8
        lo = ctx.page_ptr(4 * bank + req // 4, BFloat16) + (req % 4) * 1024 + col
        hi = ctx.page_ptr(4 * bank + 2 + req // 4, BFloat16) + (req % 4) * 1024 + col
        x = model.normalized[(req, None)].iterator
        if op == OP_OPROJ:
            x = model.attn_out[(req, None)].iterator
        elif op == OP_DOWN:
            x = model.silu_out[(req, None)].iterator
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0)
        odd = cute.make_rmem_tensor((4,), Float32)
        odd.fill(0)
        # K geometry is selected once on entry.
        cute.arch.mbarrier_wait(ctx.sem(SEM_DEPS), 0)
        for pair in cutlass.range_constexpr(rounds // 2):
            for half in cutlass.range_constexpr(2):
                turn = pair * 2 + half
                start = turn * 1024
                if cutlass.const_expr(qkv):
                    start = (turn * 2 + bank) * 1024
                activations = []
                for j in cutlass.range_constexpr(4):
                    activations.append(read_words(x + start + col + j * 32))
                cute.arch.mbarrier_wait(ctx.sem(IMM_FULL0 + bank), turn & 1)
                if turn == 0:
                    mark(ctx, CONSUMER_READY_BASE + warp)
                aa, bb = [], []
                for j in cutlass.range_constexpr(4):
                    aa.append(read_shared_words(lo + j * 32))
                    bb.append(read_shared_words(hi + j * 32))
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(ctx.sem(BANK_FREE0 + bank))
                for j in cutlass.range_constexpr(4):
                    a, b = aa[j], bb[j]
                    v = activations[j]
                    r0, r1, r2, r3 = mma_16816(a[0], b[0], a[1], b[1], v[0], v[1],
                                                Float32(0), Float32(0), Float32(0), Float32(0))
                    s0, s1, s2, s3 = mma_16816(a[2], b[2], a[3], b[3], v[2], v[3], r0, r1, r2, r3)
                    if cutlass.const_expr(half == 0):
                        acc[0] = acc[0] + s0
                        acc[1] = acc[1] + s1
                        acc[2] = acc[2] + s2
                        acc[3] = acc[3] + s3
                    else:
                        if cutlass.const_expr(qkv):
                            acc[0] = acc[0] + s0
                            acc[1] = acc[1] + s1
                            acc[2] = acc[2] + s2
                            acc[3] = acc[3] + s3
                        else:
                            odd[0] = odd[0] + s0
                            odd[1] = odd[1] + s1
                            odd[2] = odd[2] + s2
                            odd[3] = odd[3] + s3
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        partials = ctx.page_tensor(10, Float32, cute.make_layout(2048))
        store_partials(partials, warp, acc[0], acc[1], acc[2], acc[3], lane)
        odd_partials = ctx.page_tensor(8, Float32, cute.make_layout(2048))
        if cutlass.const_expr(not qkv):
            store_partials(odd_partials, warp, odd[0], odd[1], odd[2], odd[3], lane)
        consumer_sync(ctx)
        tid = warp * 32 + lane
        k_warps = 16 if cutlass.const_expr(qkv) else 8
        if op == OP_UPGATE:
            if tid < UPGATE_ROWS * BATCH:
                gate_sum, up_sum = Float32(0), Float32(0)
                for w in cutlass.range_constexpr(8):
                    gate_sum = gate_sum + partials[w * 128 + tid]
                    up_sum = up_sum + partials[(8 + w) * 128 + tid]
                for w in cutlass.range_constexpr(8):
                    gate_sum = gate_sum + odd_partials[w * 128 + tid]
                    up_sum = up_sum + odd_partials[(8 + w) * 128 + tid]
                gate = round_bf16(gate_sum)
                exponential = cute.math.exp2(gate * Float32(-1.4426950408889634), approx=True, ftz=True)
                silu = round_bf16(gate * cute.math.rcp(Float32(1.0) + exponential, approx=True, ftz=True))
                model.silu_out[(tid % BATCH, ctx.inst(W_START) * UPGATE_ROWS + tid // BATCH)] = (silu * round_bf16(up_sum)).to(BFloat16)
        else:
            if tid < 2048 // k_warps:
                base = (tid // 128) * k_warps * 128 + tid % 128
                total = Float32(0)
                for i in cutlass.range_constexpr(k_warps):
                    total = total + partials[base + i * 128]
                if cutlass.const_expr(not qkv):
                    for i in cutlass.range_constexpr(8):
                        total = total + odd_partials[base + i * 128]
                out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4, cute.make_layout(ROWS * BATCH))
                out[tid] = total
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def projection_signal(self, ctx, model, op: cutlass.Constexpr):
        base = ctx.inst(W_SIG_BASE)
        if base >= 0:
            tile = ctx.inst(W_START)
            divisor = ctx.inst(W_SIG_DIV)
            if cutlass.const_expr(op == OP_QKV):
                expected = self.dims.head_dim // QKV_ROWS
            elif cutlass.const_expr(op == OP_UPGATE):
                expected = self.dims.inter // UPGATE_ROWS
            else:
                expected = self.dims.hidden // ROWS
            if divisor == expected:
                signal_add(model.bar, base + tile // expected)
            else:
                signal_add(model.bar, base + tile // divisor)

    @cute.jit
    def stream_store(self,ctx,model,op:cutlass.Constexpr):
        lane=ctx.lane;b=lane//4;q=lane%4
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(ROWS*BATCH))
        accs=[]
        for k in cutlass.range_constexpr(RUNS):
            a=cute.make_rmem_tensor((4,),Float32)
            row=LANE_ROWS*q+4*k
            for j in cutlass.range_constexpr(4):a[j]=out[(row+j)*BATCH+b]
            accs.append(a)
        self.finish(ctx,model,op,ctx.inst(W_LAYER),ctx.inst(W_START),b,q,accs)
        cute.arch.sync_warp()
        if lane==0:self.projection_signal(ctx, model, op)
        mark(ctx,SIGNAL)

    @cute.jit
    def qkv16_store(self,ctx,model):
        lane=ctx.lane;b=lane//4;q=lane%4
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(QKV_ROWS*BATCH))
        vals=cute.make_rmem_tensor((4,),BFloat16)
        for j in cutlass.range_constexpr(4):
            vals[j]=out[(q*4+j)*BATCH+b].to(Float32).to(BFloat16)
        base=model.qkv_out[(b,None)].iterator+ctx.inst(W_START)*QKV_ROWS+q*4
        ptr=cute.make_ptr(BFloat16,base.toint(),cute.AddressSpace.gmem,assumed_align=8)
        cute.autovec_copy(vals,cute.make_tensor(ptr,cute.make_layout(4)))
        cute.arch.sync_warp()
        if lane==0:self.projection_signal(ctx, model, OP_QKV)
        mark(ctx,SIGNAL)

    @cute.jit
    def matvec_storer(self,ctx,model):
        for lid in cutlass.range_constexpr(8,11):page_wait(ctx,lid,STORER)
        if ctx.lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE),0);cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT),0)
        mark(ctx,STORE_BEGIN)
        if ctx.opcode==OP_QKV:self.qkv16_store(ctx,model)
        elif ctx.opcode==OP_OPROJ:self.stream_store(ctx,model,OP_OPROJ)
        elif ctx.opcode == OP_UPGATE:
            if ctx.lane == 0:
                self.projection_signal(ctx, model, OP_UPGATE)
            mark(ctx, SIGNAL)
        elif ctx.opcode==OP_DOWN:self.stream_store(ctx,model,OP_DOWN)
        elif ctx.opcode==OP_LMHEAD:self.stream_store(ctx,model,OP_LMHEAD)
        for lid in cutlass.range_constexpr(11):page_release(ctx,lid,STORER)
        mark(ctx,STORE_END)

    @cute.jit
    def finish(self, ctx, model, op: cutlass.Constexpr, layer, tile, b, q, accs):
        """Op epilogue of one lane: its 8 rows (UpGate: 4 intermediate rows) of request b."""
        d = self.dims
        if cutlass.const_expr(op == OP_QKV):
            vals = cute.make_rmem_tensor((LANE_ROWS,), BFloat16)
            for k in cutlass.range_constexpr(RUNS):
                for j in cutlass.range_constexpr(4):
                    vals[4 * k + j] = accs[k][j].to(Float32).to(BFloat16)
            base = model.qkv_out[(b, None)].iterator + tile * ROWS + LANE_ROWS * q
            ptr = cute.make_ptr(BFloat16, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(LANE_ROWS)))
        elif cutlass.const_expr(op == OP_LMHEAD):
            vals = cute.make_rmem_tensor((LANE_ROWS,), Float32)
            for k in cutlass.range_constexpr(RUNS):
                for j in cutlass.range_constexpr(4):
                    vals[4 * k + j] = round_bf16(accs[k][j])
            base = model.logits[(b, None)].iterator + tile * ROWS + LANE_ROWS * q
            ptr = cute.make_ptr(Float32, base.toint(), cute.AddressSpace.gmem, assumed_align=16)
            cute.autovec_copy(vals, cute.make_tensor(ptr, cute.make_layout(LANE_ROWS)))
        else:
            # O / Down: new residual rows, and their sum of squares for the next norm site.
            residual = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2,
                                        cute.make_layout(BATCH * ROWS))
            vals = cute.make_rmem_tensor((LANE_ROWS,), BFloat16)
            s = Float32(0.0)
            for k in cutlass.range_constexpr(RUNS):
                for j in cutlass.range_constexpr(4):
                    v = (residual[b * ROWS + LANE_ROWS * q + 4 * k + j].to(Float32)
                         + round_bf16(accs[k][j])).to(BFloat16)
                    vals[4 * k + j] = v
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
                model.norm_stats[(site, b, tile)] = s
