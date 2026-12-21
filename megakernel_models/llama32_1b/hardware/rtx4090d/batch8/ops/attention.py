"""Batch-eight grouped-query attention on SM89.

Each task covers a contiguous history partition for one request and KV head.
The nondependent loader streams the original BF16 cache through two 64-token
K/V banks. Eight warps compute QK and PV with BF16 tensor-core operands and
FP32 accumulation. Four head warps compute base-two softmax weights, retaining
one denominator contribution per lane until the end of the partition. The
output page holds separate probability and rescaling buffers for both banks.

The last partition appends the current rotated K and raw V. The last arriving
partition combines all FP32 partials in partition order and publishes the head.
"""
from .events import release_unused
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32

from Megatemplate.arch.sm89 import copy_page_rows, weight_cache_policy, cp_async_arrive, cp_async_g2s
from Megatemplate.sync import wait_header_poll as wait_header
from Megatemplate.sync import arrive_last, signal_add
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.arch.sm89 import mbarrier_wait
from Megatemplate.arch.sm89 import mbarrier_arrive
from ..instructions import (
    BATCH, PARTITIONS, W_FINAL_SIGNAL, W_KV_HEAD, W_LAYER, W_N_PARTITIONS, W_PARTITION, W_REQUEST,
    partial_stride,
)
from .events import consumer_sync
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE,
    K_FULL0, K_FREE0, V_FULL0, V_FREE0, MERGE_DECISION, MERGE_INPUT, SCORE_READY0,
    AT_KV, AT_CONST, AT_RAW, AT_UNUSED, AT_MERGE_IN, AT_OUT, OUT_MERGED,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release,
)


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


@dsl_user_op
def pack_bf16(lo, hi, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Uint32], read_only_args=[Float32(lo), Float32(hi)], loc=loc, ip=ip)


@dsl_user_op
def mma_1688(a0, a1, b0, c0, c1, c2, c3, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{{$w0},{$w1},{$w2},{$w3}}, {{$r0},{$r1}}, {{$r2}}, {{$r3},{$r4},{$r5},{$r6}};",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, b0, c0, c1, c2, c3], loc=loc, ip=ip)


KV_TOKENS = 64


class AttentionRoles:
    @cute.jit
    def history_range(self, ctx, model):
        """(first token, count) of this partition's immutable history."""
        p = model.pos[ctx.inst(W_REQUEST)]
        part, parts = ctx.inst(W_PARTITION), ctx.inst(W_N_PARTITIONS)
        lo = part * p // parts
        hi = (part + 1) * p // parts
        return lo, hi - lo

    @cute.jit
    def winner_flag(self, ctx):
        # Slot-private, after Q and scores. The storer writes 0/1 before DECISION.
        return cute.make_tensor(ctx.scratch_ptr(Int32) + self.cfg.scratch_bytes // 4 - 1,
                                cute.make_layout(1))

    @cute.jit
    def attention_dependent_loader(self, ctx, model):
        """Wait for this head's Q/K/V tiles, load the request's raw current Q/K/V."""
        d = self.dims
        D, G = d.head_dim, d.gqa
        kvh, b = ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        wait_header(ctx, model.bar)
        page_wait(ctx, AT_RAW, LOADER)
        mark(ctx, LOADER_COPY_BEGIN)
        row = model.qkv_out.iterator + b * d.qkv_dim
        raw = ctx.page_ptr(AT_RAW, BFloat16)
        cp_async_g2s(raw, row + kvh * G * D, G * D * 2, ctx.lane, hint="evict_first")
        cp_async_g2s(raw + G * D, row + d.q_dim + kvh * D, D * 2, ctx.lane, hint="evict_first")
        cp_async_g2s(raw + (G + 1) * D, row + d.q_dim + d.kv_dim + kvh * D, D * 2, ctx.lane, hint="evict_first")
        cp_async_arrive(ctx.sem(SEM_INPUT), ctx.lane)
        mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, LOADER_COPY_END)
        # Only the last arriver reads every partial of this (kv_head, request).
        mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.winner_flag(ctx)
        if flag[0] == 1:
            stride = partial_stride(d)
            parts = ctx.inst(W_N_PARTITIONS)
            page_wait(ctx, AT_MERGE_IN, LOADER)
            page_wait(ctx, AT_MERGE_IN + 1, LOADER)
            # One partial at a time by the whole warp: 1056 B is 66 chunks, so
            # giving a partial to each lane instead would scatter the warp over
            # as many sectors as there are partitions.
            for i in cutlass.range_constexpr(PARTITIONS):
                if i < parts:
                    dst, offset = self.partial_slot(ctx, i)
                    src = model.attn_partial[(ctx.inst(W_LAYER), kvh, b, i, None)]
                    cp_async_g2s(dst, src.iterator, stride * 4, ctx.lane, hint="evict_first")
            cp_async_arrive(ctx.sem(MERGE_INPUT), ctx.lane)
            mbarrier_wait(ctx.sem(MERGE_INPUT), 0)

    @cute.jit
    def copy_tokens(self, ctx, dst: cute.Pointer, src: cute.Pointer, count, lane):
        """Issue one contiguous 64-token bank, or a bounded prefix of a short bank."""
        D = self.dims.head_dim
        if count == KV_TOKENS:
            copy_page_rows(dst + 8*lane, src + 8*lane, KV_TOKENS*D, KV_TOKENS*D, 1, weight_cache_policy(False))
        else:
            rows_per_warp = 512 // (D * 2)
            for block in range(count // rows_per_warp):
                offset = block * rows_per_warp * D
                cp_async_g2s(dst + offset, src + offset, 512, lane, hint="evict_first")
            offset = (count // rows_per_warp) * rows_per_warp * D
            for tail in cutlass.range_constexpr(1, rows_per_warp):
                if count % rows_per_warp == tail:
                    cp_async_g2s(dst + offset, src + offset, tail * D * 2, lane, hint="evict_first")

    @cute.jit
    def attention_nondependent_loader(self, ctx, model):
        """RoPE cos/sin and this partition's immutable history K/V."""
        d = self.dims
        D = d.head_dim
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        p = model.pos[b]
        first, count = self.history_range(ctx, model)
        base = b * self.max_seq_of(model)
        for lid in cutlass.range_constexpr(AT_KV, AT_CONST + 1):
            page_wait(ctx, lid, LAUNCHER)
        mark(ctx, IMMUTABLE_BEGIN)
        # Two rows, not the Qwen3 backends' four: no q_norm/k_norm to stage.
        const = ctx.page_ptr(AT_CONST, BFloat16)
        cp_async_g2s(const, model.rope_cos[(p, None)].iterator, D * 2, ctx.lane, hint="evict_first")
        cp_async_g2s(const + D, model.rope_sin[(p, None)].iterator, D * 2, ctx.lane, hint="evict_first")
        cp_async_arrive(ctx.sem(SEM_WEIGHT), ctx.lane)
        mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        for chunk in range((count + KV_TOKENS - 1) // KV_TOKENS):
            bank = chunk & 1
            phase = (chunk // 2) & 1
            if chunk >= 2:
                mbarrier_wait(ctx.sem(K_FREE0 + bank), ((chunk // 2) - 1) & 1)
            n = Int32(KV_TOKENS)
            if count - chunk * KV_TOKENS < KV_TOKENS:
                n = count - chunk * KV_TOKENS
            token = base + first + chunk * KV_TOKENS
            self.copy_tokens(ctx, ctx.page_ptr(AT_KV + 2 * bank, BFloat16),
                             model.k_cache[(layer, kvh, token, None)].iterator, n, ctx.lane)
            # Publish K independently; next K refill need not wait for PV.
            cute.arch.cp_async_commit_group()
            if chunk >= 2:
                mbarrier_wait(ctx.sem(V_FREE0 + bank), ((chunk // 2) - 1) & 1)
            self.copy_tokens(ctx, ctx.page_ptr(AT_KV + 2 * bank + 1, BFloat16),
                             model.v_cache[(layer, kvh, token, None)].iterator, n, ctx.lane)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_warp()
            if ctx.lane == 0:
                mbarrier_arrive(ctx.sem(K_FULL0 + bank))
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            if ctx.lane == 0:
                mbarrier_arrive(ctx.sem(V_FULL0 + bank))
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def max_seq_of(self, model):
        return cute.size(model.k_cache, mode=[2]) // BATCH

    @cute.jit
    def attention_consumer(self, ctx, model):
        """Compute history QK and PV, then incorporate the current token."""
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        DL = D // 32                     # head elements per lane: 2 at D=64, 4 at D=128
        raw = ctx.page_tensor(AT_RAW, BFloat16, cute.make_layout((G + 2) * D))
        const = ctx.page_tensor(AT_CONST, BFloat16, cute.make_layout(2 * D))
        q_scratch = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(G * D))
        mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        # Warp 0: RoPE only. Llama has no q_norm/k_norm, so the sum of squares,
        # the warp reduction and the norm weight that the Qwen3 backends run
        # here are all absent, and `ns` holds the raw projected values.
        # Rounding points follow HF: q_embed = round_bf16(q*cos) + round_bf16(rot*sin), with
        # q and cos both bf16 on the way in.
        if warp == 0:
            for h in cutlass.range_constexpr(G + 1):
                is_q = h < G
                ns = []
                for i in cutlass.range_constexpr(DL):
                    ns.append(raw[h * D + lane + 32 * i].to(Float32))
                for i in cutlass.range_constexpr(DL):
                    # rotate_half's partner is D/2 elements away, i.e. DL//2
                    # lane-strides: i +/- 1 at D=64, i +/- 2 at D=128.
                    rot = -ns[i + DL // 2] if i < DL // 2 else ns[i - DL // 2]
                    cos = const[lane + 32 * i].to(Float32)
                    sin = const[D + lane + 32 * i].to(Float32)
                    o = (round_bf16(ns[i] * cos) + round_bf16(rot * sin)).to(BFloat16)
                    if cutlass.const_expr(is_q):
                        q_scratch[h * D + lane + 32 * i] = o.to(Float32)
                    else:
                        raw[G * D + lane + 32 * i] = o
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(SEM_ACT))
        mbarrier_wait(ctx.sem(SEM_ACT), 0)
        qs = []
        for h in cutlass.range_constexpr(G):
            qg = cute.zipped_divide(cute.make_tensor(ctx.scratch_ptr(Float32) + h * D,
                                                    cute.make_layout(D)), (DL,))
            qf = cute.make_fragment_like(qg[(None, lane)])
            cute.autovec_copy(qg[(None, lane)], qf)
            qs.append(qf.load())
        m = Float32(-float("inf"))
        s = Float32(0.0)
        acc = cute.make_rmem_tensor((DL,), Float32)
        for i in cutlass.range_constexpr(DL):
            acc[i] = Float32(0.0)
        scores = cute.make_tensor(ctx.scratch_ptr(Float32) + G * D,
                                  cute.make_layout(2 * G * KV_TOKENS))
        # The rotated query is constant across all history tiles.
        packed_q = cute.make_rmem_tensor((8,), Uint32)
        if warp < 8:
            query_row = (lane // 4) % G
            pair = (lane % 4) * 2
            for step in cutlass.range_constexpr(8):
                col = step * 8 + pair
                packed_q[step] = pack_bf16(q_scratch[query_row * D + col], q_scratch[query_row * D + col + 1])
        # The output page is already held. Each KV bank owns two probability rows per head.
        probability = cute.make_tensor(ctx.page_ptr(AT_OUT,BFloat16)+1024,cute.make_layout(2*2*G*32))
        prob_words = cute.make_tensor(cute.recast_ptr(probability.iterator,dtype=Uint32),cute.make_layout(2*2*G*16))
        rescale = cute.make_tensor(ctx.page_ptr(AT_OUT,Float32)+768,cute.make_layout(2*2*G))
        pv0,pv1,pv2,pv3=Float32(0),Float32(0),Float32(0),Float32(0)
        _, count = self.history_range(ctx, model)
        for chunk in range((count + KV_TOKENS - 1) // KV_TOKENS):
            bank = chunk & 1
            phase = (chunk // 2) & 1
            mbarrier_wait(ctx.sem(K_FULL0 + bank), phase)
            # K can be refilled early, but the score scratch is still read by
            # old PV. All G previous PV-reader V_FREE arrivals guard score-bank reuse.
            if chunk >= 2:
                mbarrier_wait(ctx.sem(V_FREE0 + bank), ((chunk // 2) - 1) & 1)
            n = Int32(KV_TOKENS)
            if count - chunk * KV_TOKENS < KV_TOKENS:
                n = count - chunk * KV_TOKENS
            kp = ctx.page_tensor(AT_KV + 2 * bank, BFloat16, cute.make_layout(KV_TOKENS * D))
            vp = ctx.page_tensor(AT_KV + 2 * bank + 1, Uint16, cute.make_layout(KV_TOKENS * D))
            # Q scratch contains exact BF16 values promoted to FP32 by RoPE.
            # Packing those values loses no precision. Eight warps cover64keys;
            # all16 still participate in unchanged readiness/free protocols.
            if warp < 8 and warp * 8 < n:
                g, t = lane // 4, lane % 4
                kt = warp * 8 + g
                ku = ctx.page_tensor(AT_KV + 2 * bank, Uint32,
                                     cute.make_layout(KV_TOKENS * D // 2))
                c0=Float32(0);c1=Float32(0);c2=Float32(0);c3=Float32(0)
                for step in cutlass.range_constexpr(8):
                    qa=packed_q[step]
                    kb=Uint32(0)
                    if kt < n:kb=ku[kt * (D // 2) + step * 4 + t].to(Uint32)
                    c0,c1,c2,c3=mma_1688(qa,qa,kb,c0,c1,c2,c3)
                if g < G:
                    token=warp * 8 + 2 * t
                    if token < n:scores[(bank * G + g) * KV_TOKENS + token]=c0 * (d.attn_scale * 1.4426950408889634)
                    if token + 1 < n:scores[(bank * G + g) * KV_TOKENS + token + 1]=c1 * (d.attn_scale * 1.4426950408889634)
            cute.arch.sync_warp()
            if lane == 0:
                mbarrier_arrive(ctx.sem(SCORE_READY0 + bank))
                mbarrier_arrive(ctx.sem(K_FREE0 + bank))
            if warp < 8:
                mbarrier_wait(ctx.sem(SCORE_READY0 + bank),phase)
            for half in cutlass.range_constexpr(2):
                if half*32 < n:
                    if warp < G:
                        score=Float32(-float('inf'))
                        if half*32+lane<n:
                            score=scores[(bank*G+warp)*KV_TOKENS+half*32+lane]
                        # Any finite pivot gives the same softmax quotient.
                        # A shift larger than 32 base-two units triggers a new pivot.
                        updated = m
                        corr = Float32(1)
                        if cute.arch.vote_any_sync(score > m + Float32(32)):
                            updated = cute.math.max(m, cute.arch.warp_reduction_max(score))
                            corr = cute.math.exp2(m-updated, fastmath=True)
                        e=cute.math.exp2(score-updated, fastmath=True)
                        s=s*corr+e
                        probability[((2*bank+half)*G+warp)*32+lane]=e.to(BFloat16)
                        m=updated
                        if lane==0:
                            rescale[(2*bank+half)*G+warp]=corr
            # Four softmax warps have deposited both 32-token rounds.
            # V_FREE guards the previous generation of this same probability bank.
            consumer_sync(ctx)
            if warp < 8:
                mbarrier_wait(ctx.sem(V_FULL0 + bank),phase)
            for half in cutlass.range_constexpr(2):
                if half*32 < n:
                    if warp<8:
                        g,t=lane//4,lane%4
                        if g<G:
                            pv0=pv0*rescale[(2*bank+half)*G+g]
                            pv1=pv1*rescale[(2*bank+half)*G+g]
                        for step in cutlass.range_constexpr(4):
                            if half*32+step*8<n:
                                pair=step*8+2*t
                                pa=Uint32(0)
                                if g<G:
                                    pa=prob_words[((2*bank+half)*G+g)*16+pair//2].to(Uint32)
                                token=half*32+pair
                                vl=Uint32(0)
                                vh=Uint32(0)
                                if token<n:vl=vp[token*D+warp*8+g].to(Uint16).to(Uint32)
                                if token+1<n:vh=vp[(token+1)*D+warp*8+g].to(Uint16).to(Uint32)
                                pv0,pv1,pv2,pv3=mma_1688(pa,Uint32(0),(vl | (vh << 16)),pv0,pv1,pv2,pv3)
            cute.arch.sync_warp()
            if warp<8 and lane==0:
                mbarrier_arrive(ctx.sem(V_FREE0+bank))
        # Hand the eight column tiles back to the four per-head current-token
        # and merge warps after all QK readers have finished with score scratch.
        consumer_sync(ctx)
        if warp<8:
            g,t=lane//4,lane%4
            if g<G:
                scores[g*D+8*warp+2*t]=pv0
                scores[g*D+8*warp+2*t+1]=pv1
        consumer_sync(ctx)
        if warp<G:
            for i in cutlass.range_constexpr(DL):
                acc[i]=scores[warp*D+lane*DL+i]
        # The pivot correction is uniform across each head warp, so the
        # 32 lane-local FP32 denominator sums need only one final reduction.
        if warp < G:
            s = cute.arch.warp_reduction_sum(s)
        # The last partition appends the current token after its history.
        last_part = ctx.inst(W_PARTITION) == ctx.inst(W_N_PARTITIONS) - 1
        if last_part and warp < G:
            cur_k = cute.zipped_divide(cute.make_tensor(raw.iterator + G * D, cute.make_layout(D)), (DL,))
            cur_v = cute.zipped_divide(cute.make_tensor(raw.iterator + (G + 1) * D, cute.make_layout(D)), (DL,))
            cur_kf = cute.make_fragment_like(cur_k[(None, lane)])
            cur_vf = cute.make_fragment_like(cur_v[(None, lane)])
            cute.autovec_copy(cur_k[(None, lane)], cur_kf)
            cute.autovec_copy(cur_v[(None, lane)], cur_vf)
            # This warp's own q head, reloaded from scratch: no dynamic choice of a register vector.
            own_q = cute.zipped_divide(cute.make_tensor(ctx.scratch_ptr(Float32) + warp * D,
                                                       cute.make_layout(D)), (DL,))
            own_qf = cute.make_fragment_like(own_q[(None, lane)])
            cute.autovec_copy(own_q[(None, lane)], own_qf)
            score = (own_qf.load() * cur_kf.load().to(Float32)).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            score = cute.arch.warp_reduction_sum(score) * (d.attn_scale * 1.4426950408889634)
            m_new = cute.math.max(m, score)
            corr = cute.math.exp2(m - m_new, fastmath=True)
            e = cute.math.exp2(score - m_new, fastmath=True)
            s = s * corr + e
            for i in cutlass.range_constexpr(DL):
                acc[i] = acc[i] * corr + e * cur_vf[i].to(Float32)
            m = m_new
        if warp < G:
            output = ctx.page_tensor(AT_OUT, Float32, cute.make_layout(partial_stride(d)))
            for i in cutlass.range_constexpr(DL):
                output[warp * D + lane * DL + i] = acc[i]
            if lane == 0:
                output[G * D + 2 * warp] = m
                output[G * D + 2 * warp + 1] = s
        cute.arch.sync_warp()
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.winner_flag(ctx)
        if flag[0] == 1:
            if warp < G:
                mbarrier_wait(ctx.sem(MERGE_INPUT), 0)
                self.merge_head(ctx, warp)
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def partial_slot(self, ctx, p):
        """SMEM start (fp32 pointer) of partial p: PER_PAGE partials per merge page."""
        stride = partial_stride(self.dims)
        per_page = self.cfg.page_bytes // (stride * 4)
        address = ctx.page_ptr(AT_MERGE_IN + p // per_page, Float32) + (p % per_page) * stride
        return cute.make_ptr(Float32, address.toint(), cute.AddressSpace.smem, assumed_align=16), 0

    @cute.jit
    def merge_head(self, ctx, h):
        """WHOLE WARP: combine all partitions' (m, s, acc) of q head h, fixed order."""
        d = self.dims
        D, G, lane = d.head_dim, d.gqa, ctx.lane
        DL = D // 32
        stride = partial_stride(d)
        parts = ctx.inst(W_N_PARTITIONS)
        m_all = Float32(-float("inf"))
        for p in range(parts):
            ptr, _ = self.partial_slot(ctx, p)
            part = cute.make_tensor(ptr, cute.make_layout(stride))
            m_all = cute.math.max(m_all, part[G * D + 2 * h])
        denom = Float32(0.0)
        out = cute.make_rmem_tensor((DL,), Float32)
        for i in cutlass.range_constexpr(DL):
            out[i] = Float32(0.0)
        for p in range(parts):
            ptr, _ = self.partial_slot(ctx, p)
            part = cute.make_tensor(ptr, cute.make_layout(stride))
            m_p = part[G * D + 2 * h]
            # An empty partition (m = -inf, s = 0) contributes nothing.
            f = Float32(0.0)
            if m_p > Float32(-float("inf")):
                f = cute.math.exp2(m_p - m_all, fastmath=True)
            denom = denom + part[G * D + 2 * h + 1] * f
            for i in cutlass.range_constexpr(DL):
                out[i] = out[i] + part[h * D + lane * DL + i] * f
        merged = cute.make_tensor(ctx.page_ptr(AT_OUT, BFloat16) + OUT_MERGED // 2,
                                  cute.make_layout(G * D))
        for i in cutlass.range_constexpr(DL):
            merged[h * D + lane * DL + i] = (out[i] / denom).to(BFloat16)

    @cute.jit
    def attention_storer(self, ctx, model):
        """Publish the partial and current K/V; the last arrival stores the merged heads."""
        d, lane = self.dims, ctx.lane
        D, G = d.head_dim, d.gqa
        DL = D // 32
        release_unused(ctx, AT_UNUSED[0], AT_UNUSED[-1])
        page_wait(ctx, AT_OUT, STORER)
        if lane == 0:
            mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        # DONE comes later: waiting for it here would make a cycle
        # consumer -> DECISION -> storer -> DONE -> consumer.
        mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        mark(ctx, STORE_BEGIN)
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        part = ctx.inst(W_PARTITION)
        stride = partial_stride(d)
        output = ctx.page_tensor(AT_OUT, Float32, cute.make_layout(stride))
        for i in cutlass.range_constexpr((stride + 31) // 32):
            off = lane + 32 * i
            if off < stride:
                value = Float32(0.0)
                if off < G * D + 2 * G:
                    value = output[off]
                model.attn_partial[(layer, kvh, b, part, off)] = value
        if part == ctx.inst(W_N_PARTITIONS) - 1:
            raw = ctx.page_tensor(AT_RAW, BFloat16, cute.make_layout((G + 2) * D))
            row = b * self.max_seq_of(model) + model.pos[b]
            for i in cutlass.range_constexpr(DL):
                off = lane + 32 * i
                model.k_cache[(layer, kvh, row, off)] = raw[G * D + off]
                model.v_cache[(layer, kvh, row, off)] = raw[(G + 1) * D + off]
        cute.arch.sync_warp()
        flag = self.winner_flag(ctx)
        if lane == 0:
            winner = arrive_last(model.bar, ctx.inst(W_SIG_BASE), ctx.inst(W_N_PARTITIONS))
            flag[0] = winner
            mbarrier_arrive(ctx.sem(MERGE_DECISION))
        cute.arch.sync_warp()
        mbarrier_wait(ctx.sem(SEM_DONE), 0)
        if flag[0] == 1:
            merged = cute.make_tensor(ctx.page_ptr(AT_OUT, BFloat16) + OUT_MERGED // 2,
                                      cute.make_layout(G * D))
            for i in cutlass.range_constexpr(G * D // 32):
                off = lane + 32 * i
                model.attn_out[(b, kvh * G * D + off)] = merged[off]
            cute.arch.sync_warp()
            if lane == 0:
                signal_add(model.bar, ctx.inst(W_FINAL_SIGNAL))
            mark(ctx, SIGNAL)
        else:
            # The merge input page is only acquired by the winner's loader.
            page_wait(ctx, AT_MERGE_IN, STORER)
            page_wait(ctx, AT_MERGE_IN + 1, STORER)
        mark(ctx, STORE_END)
        for lid in cutlass.range_constexpr(AT_KV, AT_RAW + 1):
            page_release(ctx, lid, STORER)
        page_release(ctx, AT_MERGE_IN, STORER)
        page_release(ctx, AT_MERGE_IN + 1, STORER)
        page_release(ctx, AT_OUT, STORER)
