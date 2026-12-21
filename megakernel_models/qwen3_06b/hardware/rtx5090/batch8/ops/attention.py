"""Batch8 attention: one task per (layer, kv_head, request, partition).

Partition p of request b owns history tokens [p*pos//P, (p+1)*pos//P) of that
request, streamed through two 32-token K/V banks by the nondependent loader
(history is immutable during this step). The last partition also owns the
current token, whose raw K/V are dependent inputs; its storer appends the
normalized/rotated K and raw V row. Sixteen consumer warps compute QK scores
for 2 tokens each per bank; warps 0..G-1 then run the exact sequential online
softmax for their q head. The last arriving partition merges all partials
(fixed partition order) and publishes attn_out[b, head G-block].

Pages: 0..3 KV banks (K0, V0, K1, V1), 4 norm + RoPE constants, 5 raw Q/K/V,
6..7 unused, 8..9 all partials (winner only), 10 this partial + merged output.
Scratch: normalized Q (fp32 [G, D]) and two banks of scores (fp32 [2, G, 32]).
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import wait_header, arrive_last, signal_add
from ..instructions import (
    BATCH, PARTITIONS, W_FINAL_SIGNAL, W_KV_HEAD, W_LAYER, W_N_PARTITIONS, W_PARTITION, W_REQUEST,
    partial_stride,
)
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_PARTIAL, SEM_ACT, SEM_DONE,
    KV_FULL0, KV_FREE0, MERGE_DECISION, MERGE_INPUT, SCORE_READY0,
    AT_KV, AT_CONST, AT_RAW, AT_UNUSED, AT_MERGE_IN, AT_OUT, OUT_MERGED,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release,
)


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


KV_TOKENS = 32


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
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            fence_dependency_global()
            mark(ctx, LOADER_COPY_BEGIN)
            row = model.qkv_out.iterator + b * d.qkv_dim
            raw = ctx.page_ptr(AT_RAW, BFloat16)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), (G + 2) * D * 2)
            bulk_g2s(raw, row + kvh * G * D, G * D * 2, ctx.sem(SEM_INPUT))
            bulk_g2s(raw + G * D, row + d.q_dim + kvh * D, D * 2, ctx.sem(SEM_INPUT))
            bulk_g2s(raw + (G + 1) * D, row + d.q_dim + d.kv_dim + kvh * D, D * 2, ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        mark(ctx, LOADER_COPY_END)
        # Only the last arriver reads every partial of this (kv_head, request).
        cute.arch.mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.winner_flag(ctx)
        if flag[0] == 1:
            stride = partial_stride(d)
            parts = ctx.inst(W_N_PARTITIONS)
            page_wait(ctx, AT_MERGE_IN, LOADER)
            page_wait(ctx, AT_MERGE_IN + 1, LOADER)
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                fence_dependency_global()
                src = model.attn_partial[(ctx.inst(W_LAYER), kvh, b, 0, None)]
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MERGE_INPUT), parts * stride * 4)
            cute.arch.sync_warp()
            # One partial per lane; physical pages need not be adjacent.
            if ctx.lane < parts:
                dst, offset = self.partial_slot(ctx, ctx.lane)
                src = model.attn_partial[(ctx.inst(W_LAYER), kvh, b, ctx.lane, None)]
                bulk_g2s(dst, src.iterator, stride * 4, ctx.sem(MERGE_INPUT))
            cute.arch.mbarrier_wait(ctx.sem(MERGE_INPUT), 0)

    @cute.jit
    def attention_nondependent_loader(self, ctx, model):
        """Norm/RoPE constants and this partition's immutable history K/V."""
        d = self.dims
        D = d.head_dim
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        p = model.pos[b]
        first, count = self.history_range(ctx, model)
        base = b * self.max_seq_of(model)
        for lid in cutlass.range_constexpr(AT_KV, AT_CONST + 1):
            page_wait(ctx, lid, LAUNCHER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            mark(ctx, IMMUTABLE_BEGIN)
            const = ctx.page_ptr(AT_CONST, BFloat16)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT), 4 * D * 2)
            bulk_g2s(const, model.q_norm[(layer, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(const + D, model.k_norm[(layer, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(const + 2 * D, model.rope_cos[(p, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(const + 3 * D, model.rope_sin[(p, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        for chunk in range((count + KV_TOKENS - 1) // KV_TOKENS):
            bank = chunk & 1
            if chunk >= 2:
                cute.arch.mbarrier_wait(ctx.sem(KV_FREE0 + bank), ((chunk // 2) - 1) & 1)
            n = Int32(KV_TOKENS)
            if count - chunk * KV_TOKENS < KV_TOKENS:
                n = count - chunk * KV_TOKENS
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(KV_FULL0 + bank), n * D * 4)
            cute.arch.sync_warp()
            # Contiguous rows: one bulk copy per K and V of the whole chunk.
            if ctx.lane == 0:
                token = base + first + chunk * KV_TOKENS
                bulk_g2s(ctx.page_ptr(AT_KV + 2 * bank, BFloat16),
                         model.k_cache[(layer, kvh, token, None)].iterator, n * D * 2,
                         ctx.sem(KV_FULL0 + bank))
                bulk_g2s(ctx.page_ptr(AT_KV + 2 * bank + 1, BFloat16),
                         model.v_cache[(layer, kvh, token, None)].iterator, n * D * 2,
                         ctx.sem(KV_FULL0 + bank))
            # No wait on KV_FULL here: both banks stay in flight. The consumers
            # wait on FULL; bank reuse waits on FREE above.
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def max_seq_of(self, model):
        return cute.size(model.k_cache, mode=[2]) // BATCH

    @cute.jit
    def attention_consumer(self, ctx, model):
        """Parallel QK scores, then exact per-head online softmax on warps 0..G-1."""
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        raw = ctx.page_tensor(AT_RAW, BFloat16, cute.make_layout((G + 2) * D))
        const = ctx.page_tensor(AT_CONST, BFloat16, cute.make_layout(4 * D))
        q_scratch = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(G * D))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        # Independent Q/Q/K heads: same per-head lane/FMA/reduction/BF16/RoPE order.
        for h in cutlass.range_constexpr(G + 1):
            if warp == h:
                is_q = h < G
                xs = []
                ss = Float32(0.0)
                for i in cutlass.range_constexpr(4):
                    xv = raw[h * D + lane + 32 * i].to(Float32)
                    xs.append(xv)
                    ss = ss + xv * xv
                ss = cute.arch.warp_reduction_sum(ss)
                rstd = cute.math.rsqrt(ss / D + d.eps)
                ns = []
                for i in cutlass.range_constexpr(4):
                    nw = const[(0 if is_q else D) + lane + 32 * i].to(Float32)
                    ns.append(round_bf16(nw * round_bf16(xs[i] * rstd)))
                for i in cutlass.range_constexpr(4):
                    rot = -ns[i + 2] if i < 2 else ns[i - 2]
                    cos = const[2 * D + lane + 32 * i].to(Float32)
                    sin = const[3 * D + lane + 32 * i].to(Float32)
                    o = (round_bf16(ns[i] * cos) + round_bf16(rot * sin)).to(BFloat16)
                    if cutlass.const_expr(is_q):
                        q_scratch[h * D + lane + 32 * i] = o.to(Float32)
                    else:
                        raw[G * D + lane + 32 * i] = o
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_ACT), 0)
        qs = []
        for h in cutlass.range_constexpr(G):
            qg = cute.zipped_divide(cute.make_tensor(ctx.scratch_ptr(Float32) + h * D,
                                                    cute.make_layout(D)), (4,))
            qf = cute.make_fragment_like(qg[(None, lane)])
            cute.autovec_copy(qg[(None, lane)], qf)
            qs.append(qf.load())
        m = Float32(-float("inf"))
        s = Float32(0.0)
        acc = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            acc[i] = Float32(0.0)
        scores = cute.make_tensor(ctx.scratch_ptr(Float32) + G * D,
                                  cute.make_layout(2 * G * KV_TOKENS))
        _, count = self.history_range(ctx, model)
        for chunk in range((count + KV_TOKENS - 1) // KV_TOKENS):
            bank = chunk & 1
            phase = (chunk // 2) & 1
            cute.arch.mbarrier_wait(ctx.sem(KV_FULL0 + bank), phase)
            n = Int32(KV_TOKENS)
            if count - chunk * KV_TOKENS < KV_TOKENS:
                n = count - chunk * KV_TOKENS
            kp = ctx.page_tensor(AT_KV + 2 * bank, BFloat16, cute.make_layout(KV_TOKENS * D))
            vp = ctx.page_tensor(AT_KV + 2 * bank + 1, BFloat16, cute.make_layout(KV_TOKENS * D))
            for local_t in range(warp, n, cw):
                kptr = cute.make_ptr(BFloat16, (kp.iterator + local_t * D).toint(),
                                     cute.AddressSpace.smem, assumed_align=128)
                kg = cute.zipped_divide(cute.make_tensor(kptr, cute.make_layout(D)), (4,))
                kf = cute.make_fragment_like(kg[(None, lane)])
                cute.autovec_copy(kg[(None, lane)], kf)
                kv = kf.load().to(Float32)
                for h in cutlass.range_constexpr(G):
                    score = (qs[h] * kv).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                    score = cute.arch.warp_reduction_sum(score) * d.attn_scale
                    if lane == 0:
                        scores[(bank * G + h) * KV_TOKENS + local_t] = score
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SCORE_READY0 + bank))
            if warp < G:
                cute.arch.mbarrier_wait(ctx.sem(SCORE_READY0 + bank), phase)
                # One chunk-wide rescale instead of a per-token recurrence: lane j
                # holds token j's score; the chunk max and weights come from one
                # warp reduction, then V accumulates with independent FMAs.
                score_lane = Float32(-float("inf"))
                if lane < n:
                    score_lane = scores[(bank * G + warp) * KV_TOKENS + lane]
                m_chunk = cute.arch.warp_reduction_max(score_lane)
                m_new = cute.math.max(m, m_chunk)
                corr = cute.math.exp(m - m_new)
                e_lane = Float32(0.0)
                if lane < n:
                    e_lane = cute.math.exp(score_lane - m_new)
                s = s * corr + cute.arch.warp_reduction_sum(e_lane)
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] * corr
                for local_t in range(n):
                    vptr = cute.make_ptr(BFloat16, (vp.iterator + local_t * D).toint(),
                                         cute.AddressSpace.smem, assumed_align=128)
                    vg = cute.zipped_divide(cute.make_tensor(vptr, cute.make_layout(D)), (4,))
                    vf = cute.make_fragment_like(vg[(None, lane)])
                    cute.autovec_copy(vg[(None, lane)], vf)
                    e = cute.arch.shuffle_sync(e_lane, local_t)
                    for i in cutlass.range_constexpr(4):
                        acc[i] = acc[i] + e * vf[i].to(Float32)
                m = m_new
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0 + bank))
        # The last partition appends the current token after its history.
        last_part = ctx.inst(W_PARTITION) == ctx.inst(W_N_PARTITIONS) - 1
        if last_part and warp < G:
            cur_k = cute.zipped_divide(cute.make_tensor(raw.iterator + G * D, cute.make_layout(D)), (4,))
            cur_v = cute.zipped_divide(cute.make_tensor(raw.iterator + (G + 1) * D, cute.make_layout(D)), (4,))
            cur_kf = cute.make_fragment_like(cur_k[(None, lane)])
            cur_vf = cute.make_fragment_like(cur_v[(None, lane)])
            cute.autovec_copy(cur_k[(None, lane)], cur_kf)
            cute.autovec_copy(cur_v[(None, lane)], cur_vf)
            # This warp's own q head, reloaded from scratch: no dynamic choice of a register vector.
            own_q = cute.zipped_divide(cute.make_tensor(ctx.scratch_ptr(Float32) + warp * D,
                                                       cute.make_layout(D)), (4,))
            own_qf = cute.make_fragment_like(own_q[(None, lane)])
            cute.autovec_copy(own_q[(None, lane)], own_qf)
            score = (own_qf.load() * cur_kf.load().to(Float32)).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            score = cute.arch.warp_reduction_sum(score) * d.attn_scale
            m_new = cute.math.max(m, score)
            corr = cute.math.exp(m - m_new)
            e = cute.math.exp(score - m_new)
            s = s * corr + e
            for i in cutlass.range_constexpr(4):
                acc[i] = acc[i] * corr + e * cur_vf[i].to(Float32)
            m = m_new
        if warp < G:
            output = ctx.page_tensor(AT_OUT, Float32, cute.make_layout(partial_stride(d)))
            for i in cutlass.range_constexpr(4):
                output[warp * D + lane * 4 + i] = acc[i]
            if lane == 0:
                output[G * D + 2 * warp] = m
                output[G * D + 2 * warp + 1] = s
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        cute.arch.mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.winner_flag(ctx)
        if flag[0] == 1:
            if warp < G:
                cute.arch.mbarrier_wait(ctx.sem(MERGE_INPUT), 0)
                self.merge_head(ctx, warp)
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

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
        stride = partial_stride(d)
        parts = ctx.inst(W_N_PARTITIONS)
        m_all = Float32(-float("inf"))
        for p in range(parts):
            ptr, _ = self.partial_slot(ctx, p)
            part = cute.make_tensor(ptr, cute.make_layout(stride))
            m_all = cute.math.max(m_all, part[G * D + 2 * h])
        denom = Float32(0.0)
        out = cute.make_rmem_tensor((4,), Float32)
        for i in cutlass.range_constexpr(4):
            out[i] = Float32(0.0)
        for p in range(parts):
            ptr, _ = self.partial_slot(ctx, p)
            part = cute.make_tensor(ptr, cute.make_layout(stride))
            m_p = part[G * D + 2 * h]
            # An empty partition (m = -inf, s = 0) contributes nothing.
            f = Float32(0.0)
            if m_p > Float32(-float("inf")):
                f = cute.math.exp(m_p - m_all)
            denom = denom + part[G * D + 2 * h + 1] * f
            for i in cutlass.range_constexpr(4):
                out[i] = out[i] + part[h * D + lane * 4 + i] * f
        merged = cute.make_tensor(ctx.page_ptr(AT_OUT, BFloat16) + OUT_MERGED // 2,
                                  cute.make_layout(G * D))
        for i in cutlass.range_constexpr(4):
            merged[h * D + lane * 4 + i] = (out[i] / denom).to(BFloat16)

    @cute.jit
    def attention_storer(self, ctx, model):
        """Publish the partial and current K/V; the last arrival stores the merged heads."""
        d, lane = self.dims, ctx.lane
        D, G = d.head_dim, d.gqa
        for lid in cutlass.range_constexpr(AT_UNUSED[0], AT_UNUSED[-1] + 1):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        page_wait(ctx, AT_OUT, STORER)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        # DONE comes later: waiting for it here would make a cycle
        # consumer -> DECISION -> storer -> DONE -> consumer.
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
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
            for i in cutlass.range_constexpr(4):
                off = lane + 32 * i
                model.k_cache[(layer, kvh, row, off)] = raw[G * D + off]
                model.v_cache[(layer, kvh, row, off)] = raw[(G + 1) * D + off]
        cute.arch.sync_warp()
        flag = self.winner_flag(ctx)
        if lane == 0:
            winner = arrive_last(model.bar, ctx.inst(W_SIG_BASE), ctx.inst(W_N_PARTITIONS))
            flag[0] = winner
            cute.arch.mbarrier_arrive(ctx.sem(MERGE_DECISION))
        cute.arch.sync_warp()
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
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
