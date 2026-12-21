"""Llama-3.2-1B batch8 attention: one task per (layer, kv_head, request, partition).

Partition p of request b owns history tokens [p*pos//P, (p+1)*pos//P) of that
request, streamed through two 64-token K/V banks (8 KiB each) by the
nondependent loader (history is immutable during this step). The last partition
also owns the current token, whose raw Q/K/V are dependent inputs; its storer
appends the rotated K and raw V row. Llama has no per-head QK-norm: warp 0
applies RoPE to the raw current q/k.

Scores: each 8-lane group of a warp owns one token (16 B of K per lane), so a
warp scores 4 tokens x 4 heads per bank with three butterfly steps per head.
Softmax and P.V: warp w serves head h = w % 4 and token quarter w // 4 of every
bank. The four warps of a head compute the same running max and denominator
from the same scores, and each accumulates P.V over its own 16 tokens; the
quarters are summed in fixed order.

Merge, without a storer round trip: head warps 0..3 write this partition's
partial straight to GMEM, then one consumer lane fences and arrives on the
(kv head, request) counter. The last arriving partition's head warps read every
partition's partial back from GMEM (fixed partition order), merge, write
attn_out and publish. Measured before this change: the storer-side
arrive_last waited ~1.5 us behind its own partial and K/V stores, and the
winner's bulk copy of the partials added ~0.85 us.

Pages: 0..3 KV banks (K0, V0, K1, V1), 4 RoPE constants, 5 raw Q/K/V,
6 per-warp P.V partials, 7..10 unused.
Scratch: rotated Q (fp32 [G, D]), two banks of scores (fp32 [2, G, 64]), winner flag.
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
    KV_FULL0, KV_FREE0, SCORE_READY0,
    AT_KV, AT_CONST, AT_RAW, AT_RED, AT_UNUSED,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release, consumer_sync,
)


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


# Fine-timing words of the attention consumer (warp 0, lane 0 only).
AT_ROPE_DONE, AT_Q_LOADED, AT_C0_SCORES, AT_C0_PV, AT_HISTORY_DONE, AT_PARTIAL_WRITTEN = 112, 113, 114, 115, 116, 117
AT_DECIDED, AT_MERGED = 118, 119

# Histories of at most FAST_HISTORY tokens run in partition 0 alone: it writes
# attn_out directly, partition 1 is an empty task, and no merge round trip runs.
# Longer histories split in two: partition 1 the older half, partition 0 the
# newer half plus the current token. One plan serves both; pos decides at run time.
FAST_HISTORY = 256

# The raw page holds the current token's fp32 QKV chunk partials at byte 0 and
# their bf16 sum (exactly the split-K finisher's rounding) at RAW_BF16_BYTE.
RAW_CHUNKS = 2
RAW_BF16_BYTE = 4096

KV_TOKENS = 64          # tokens per bank: 64 x 64 dims x 2 B = one 8 KiB page
GROUP = 8               # lanes per scored token (8 lanes x 8 dims = head_dim 64)
QUARTERS = 4            # token quarters of a bank per head
QUARTER_TOKENS = KV_TOKENS // QUARTERS


@cute.jit
def mark0(ctx, word):
    if ctx.warp == 0:
        mark(ctx, word)


class AttentionRoles:
    def init_attention(self, cfg, dims):
        D, G = dims.head_dim, dims.gqa
        cw = cfg.consumer_warps
        assert D == 64 and G == 4 and G * QUARTERS == cw
        assert KV_TOKENS * D * 2 == cfg.page_bytes
        assert GROUP * 8 == D and (32 // GROUP) * cw == KV_TOKENS
        assert QUARTER_TOKENS * 2 == 32           # two quarters per 32-token lane set
        # Scratch: Q fp32 [G*D], scores fp32 [2*G*KV_TOKENS], winner flag at the end.
        assert (G * D + 2 * G * KV_TOKENS) * 4 <= cfg.scratch_bytes - 4
        assert cw * D * 4 <= cfg.page_bytes        # per-warp P.V partials, page 6
        assert RAW_CHUNKS * (G + 2) * D * 4 <= RAW_BF16_BYTE
        assert RAW_BF16_BYTE + (G + 2) * D * 2 <= cfg.page_bytes
        assert dims.hidden // 1024 == RAW_CHUNKS   # QKV split-K chunks summed here
        assert partial_stride(dims) >= G * D + 2 * G and PARTITIONS <= 32
        assert AT_UNUSED == (7, 8, 9, 10)

    @cute.jit
    def history_range(self, ctx, model):
        """(first token, count) of this partition's immutable history.

        pos <= FAST_HISTORY: partition 0 owns [0, pos), the others nothing.
        Otherwise partition q owns the q-th block counted from the newest end, so
        partition 0 holds the newest history and always the current token.
        """
        p = model.pos[ctx.inst(W_REQUEST)]
        part, parts = ctx.inst(W_PARTITION), ctx.inst(W_N_PARTITIONS)
        lo = Int32(0)
        hi = Int32(0)
        if p <= FAST_HISTORY:
            if part == 0:
                hi = p
        else:
            k = parts - 1 - part
            lo = k * p // parts
            hi = (k + 1) * p // parts
        return lo, hi - lo

    @cute.jit
    def fast_single(self, model, ctx):
        """Int32 1 when partition 0 alone holds this request's whole softmax."""
        flag = Int32(0)
        if model.pos[ctx.inst(W_REQUEST)] <= FAST_HISTORY:
            flag = Int32(1)
        return flag

    @cute.jit
    def empty_task(self, ctx, model):
        """Int32 1 (uniform) when this partition has no history and no current token."""
        _, count = self.history_range(ctx, model)
        flag = Int32(0)
        if count == 0:
            if ctx.inst(W_PARTITION) != 0:
                flag = Int32(1)
        return flag

    @cute.jit
    def winner_flag(self, ctx):
        # Slot-private, after Q and scores; written by consumer warp 0 lane 0.
        return cute.make_tensor(ctx.scratch_ptr(Int32) + self.cfg.scratch_bytes // 4 - 1,
                                cute.make_layout(1))

    @cute.jit
    def raw_bf16(self, ctx):
        """bf16 current q (G heads), k, v of this request: the summed chunk partials."""
        d = self.dims
        return cute.make_tensor(ctx.page_ptr(AT_RAW, BFloat16) + RAW_BF16_BYTE // 2,
                                cute.make_layout((d.gqa + 2) * d.head_dim))

    @cute.jit
    def max_seq_of(self, model):
        return cute.size(model.k_cache, mode=[2]) // BATCH

    @cute.jit
    def attention_dependent_loader(self, ctx, model):
        """Wait for this head's Q/K/V tiles, load the request's raw current Q/K/V.

        An empty task reads and writes nothing: only the page protocol runs.
        """
        d = self.dims
        D, G = d.head_dim, d.gqa
        kvh, b = ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        if self.empty_task(ctx, model) == 1:
            # Acquire before INPUT: the storer releases AT_RAW only after every
            # consumer arrives PARTIAL, and the consumers wait for INPUT first.
            # Releasing a page this instruction has not acquired would advance its
            # barrier phase out of order.
            page_wait(ctx, AT_RAW, LOADER)
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_INPUT))
        else:
            wait_header(ctx, model.bar)
            page_wait(ctx, AT_RAW, LOADER)
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                mark(ctx, LOADER_COPY_BEGIN)
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), RAW_CHUNKS * (G + 2) * D * 4)
            cute.arch.sync_warp()
            # The fp32 chunk partials of this request's current q (G heads), k and v.
            if ctx.lane < RAW_CHUNKS:
                fence_dependency_global()
                c = ctx.lane
                row = model.qkv_part[(c, b, None)].iterator
                dst = ctx.page_ptr(AT_RAW, Float32) + c * (G + 2) * D
                bulk_g2s(dst, row + kvh * G * D, G * D * 4, ctx.sem(SEM_INPUT))
                bulk_g2s(dst + G * D, row + d.q_dim + kvh * D, D * 4, ctx.sem(SEM_INPUT))
                bulk_g2s(dst + (G + 1) * D, row + d.q_dim + d.kv_dim + kvh * D, D * 4, ctx.sem(SEM_INPUT))
            cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
            mark(ctx, LOADER_COPY_END)

    @cute.jit
    def attention_nondependent_loader(self, ctx, model):
        """RoPE constants and this partition's immutable history K/V."""
        d = self.dims
        D = d.head_dim
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        p = model.pos[b]
        first, count = self.history_range(ctx, model)
        base = b * self.max_seq_of(model)
        for lid in cutlass.range_constexpr(AT_KV, AT_CONST + 1):
            page_wait(ctx, lid, LAUNCHER)
        if self.empty_task(ctx, model) == 1:
            # Same ordering as above for the KV and RoPE pages.
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_WEIGHT))
        else:
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                mark(ctx, IMMUTABLE_BEGIN)
                const = ctx.page_ptr(AT_CONST, BFloat16)
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT), 2 * D * 2)
                bulk_g2s(const, model.rope_cos[(p, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
                bulk_g2s(const + D, model.rope_sin[(p, None)].iterator, D * 2, ctx.sem(SEM_WEIGHT))
            for chunk in range((count + KV_TOKENS - 1) // KV_TOKENS):
                bank = chunk & 1
                if chunk >= 2:
                    cute.arch.mbarrier_wait(ctx.sem(KV_FREE0 + bank), ((chunk // 2) - 1) & 1)
                n = Int32(KV_TOKENS)
                if count - chunk * KV_TOKENS < KV_TOKENS:
                    n = count - chunk * KV_TOKENS
                fence_proxy_async()
                cute.arch.sync_warp()
                # Contiguous rows: one bulk copy per K and V of the whole chunk.
                if ctx.lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(KV_FULL0 + bank), n * D * 4)
                    token = base + first + chunk * KV_TOKENS
                    bulk_g2s(ctx.page_ptr(AT_KV + 2 * bank, BFloat16),
                             model.k_cache[(layer, kvh, token, None)].iterator, n * D * 2,
                             ctx.sem(KV_FULL0 + bank))
                    bulk_g2s(ctx.page_ptr(AT_KV + 2 * bank + 1, BFloat16),
                             model.v_cache[(layer, kvh, token, None)].iterator, n * D * 2,
                             ctx.sem(KV_FULL0 + bank))
                # No wait on KV_FULL here: both banks stay in flight. The consumers
                # wait on FULL; bank reuse waits on FREE above.
            cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
            mark(ctx, IMMUTABLE_END)

    @cute.jit
    def group_dot(self, qh, kf):
        """Dot of this lane's 8 q dims with 8 k dims, summed over the 8-lane group."""
        v = (qh * kf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
        return v

    @cute.jit
    def attention_compute(self, ctx, model):
        """RoPE, history scores/softmax/P.V and the current token; returns this warp's state."""
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        raw = self.raw_bf16(ctx)
        const = ctx.page_tensor(AT_CONST, BFloat16, cute.make_layout(2 * D))
        q_scratch = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(G * D))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        # Warp 0: q/k/v = bf16(chunk0 + chunk1), then HF RoPE (rotate_half, half = 32)
        # with its BF16 rounding points.
        if warp == 0:
            parts = ctx.page_tensor(AT_RAW, Float32, cute.make_layout(RAW_CHUNKS * (G + 2) * D))
            for i in cutlass.range_constexpr((G + 2) * D // 32):
                idx = lane + 32 * i
                acc = Float32(0.0)
                for c in cutlass.range_constexpr(RAW_CHUNKS):
                    acc = acc + parts[c * (G + 2) * D + idx]
                raw[idx] = acc.to(BFloat16)
            cute.arch.sync_warp()
            for h in cutlass.range_constexpr(G + 1):
                x0 = raw[h * D + lane].to(Float32)
                x1 = raw[h * D + lane + 32].to(Float32)
                o0 = (round_bf16(x0 * const[lane].to(Float32)) + round_bf16(-x1 * const[D + lane].to(Float32))).to(BFloat16)
                o1 = (round_bf16(x1 * const[lane + 32].to(Float32))
                      + round_bf16(x0 * const[D + lane + 32].to(Float32))).to(BFloat16)
                if cutlass.const_expr(h < G):
                    q_scratch[h * D + lane] = o0.to(Float32)
                    q_scratch[h * D + lane + 32] = o1.to(Float32)
                else:
                    raw[G * D + lane] = o0
                    raw[G * D + lane + 32] = o1
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_ACT), 0)
        mark0(ctx, AT_ROPE_DONE)
        sub = lane % GROUP
        qs = []
        for h in cutlass.range_constexpr(G):
            qptr = cute.make_ptr(Float32, (ctx.scratch_ptr(Float32) + h * D + GROUP * sub).toint(),
                                 cute.AddressSpace.smem, assumed_align=32)
            qsrc = cute.make_tensor(qptr, cute.make_layout(GROUP))
            qf = cute.make_fragment_like(qsrc)
            cute.autovec_copy(qsrc, qf)
            qs.append(qf.load())
        mark0(ctx, AT_Q_LOADED)
        head = warp % G
        quarter = warp // G
        m = Float32(-float("inf"))
        l = Float32(0.0)
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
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
            # Scores: token 4 w + lane // 8, dims 8 (lane % 8) .. + 8. Rows past n hold
            # stale bytes; every lane still joins the shuffles, only valid rows are written.
            t = (32 // GROUP) * warp + lane // GROUP
            kptr = cute.make_ptr(BFloat16, (kp.iterator + t * D + GROUP * sub).toint(),
                                 cute.AddressSpace.smem, assumed_align=16)
            ksrc = cute.make_tensor(kptr, cute.make_layout(GROUP))
            kfrag = cute.make_fragment_like(ksrc)
            cute.autovec_copy(ksrc, kfrag)
            kf = kfrag.load().to(Float32)
            for h in cutlass.range_constexpr(G):
                score = self.group_dot(qs[h], kf) * d.attn_scale
                if sub == 0 and t < n:
                    scores[(bank * G + h) * KV_TOKENS + t] = score
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SCORE_READY0 + bank))
            cute.arch.mbarrier_wait(ctx.sem(SCORE_READY0 + bank), phase)
            if chunk == 0:
                mark0(ctx, AT_C0_SCORES)
            row = (bank * G + head) * KV_TOKENS
            s_lo = Float32(-float("inf"))
            s_hi = Float32(-float("inf"))
            if lane < n:
                s_lo = scores[row + lane]
            if lane + 32 < n:
                s_hi = scores[row + lane + 32]
            m_new = cute.math.max(m, cute.arch.warp_reduction_max(cute.math.max(s_lo, s_hi)))
            corr = cute.math.exp(m - m_new)
            e_lo = Float32(0.0)
            e_hi = Float32(0.0)
            if lane < n:
                e_lo = cute.math.exp(s_lo - m_new)
            if lane + 32 < n:
                e_hi = cute.math.exp(s_hi - m_new)
            l = l * corr + cute.arch.warp_reduction_sum(e_lo + e_hi)
            acc0 = acc0 * corr
            acc1 = acc1 * corr
            e_src = e_lo
            if quarter >= 2:
                e_src = e_hi
            first_t = QUARTER_TOKENS * quarter
            source_lane = QUARTER_TOKENS * (quarter % 2)
            for j in cutlass.range_constexpr(QUARTER_TOKENS):
                e = cute.arch.shuffle_sync(e_src, source_lane + j)
                if first_t + j < n:
                    vptr = cute.make_ptr(BFloat16, (vp.iterator + (first_t + j) * D + 2 * lane).toint(),
                                         cute.AddressSpace.smem, assumed_align=4)
                    vsrc = cute.make_tensor(vptr, cute.make_layout(2))
                    vf = cute.make_fragment_like(vsrc)
                    cute.autovec_copy(vsrc, vf)
                    acc0 = acc0 + e * vf[0].to(Float32)
                    acc1 = acc1 + e * vf[1].to(Float32)
            m = m_new
            if chunk == 0:
                mark0(ctx, AT_C0_PV)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0 + bank))
        mark0(ctx, AT_HISTORY_DONE)
        # Partition 0 appends the current token after its (newest) history. All four
        # warps of a head update (m, l); only quarter 0 adds the current V.
        if ctx.inst(W_PARTITION) == 0:
            kcptr = cute.make_ptr(BFloat16, (raw.iterator + G * D + GROUP * sub).toint(),
                                  cute.AddressSpace.smem, assumed_align=16)
            kcsrc = cute.make_tensor(kcptr, cute.make_layout(GROUP))
            kcf = cute.make_fragment_like(kcsrc)
            cute.autovec_copy(kcsrc, kcf)
            kc = kcf.load().to(Float32)
            score = Float32(0.0)
            for h in cutlass.range_constexpr(G):
                s_h = self.group_dot(qs[h], kc)
                if head == h:
                    score = s_h
            score = score * d.attn_scale
            m_new = cute.math.max(m, score)
            corr = cute.math.exp(m - m_new)
            e = cute.math.exp(score - m_new)
            l = l * corr + e
            acc0 = acc0 * corr
            acc1 = acc1 * corr
            if quarter == 0:
                acc0 = acc0 + e * raw[(G + 1) * D + 2 * lane].to(Float32)
                acc1 = acc1 + e * raw[(G + 1) * D + 2 * lane + 1].to(Float32)
            m = m_new
        return acc0, acc1, m, l

    @cute.jit
    def attention_consumer(self, ctx, model):
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        if self.empty_task(ctx, model) == 1:
            # No history and no current token: join the page protocol only, after
            # both loaders have acquired their pages (INPUT, WEIGHT).
            cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
            cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
            cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))
        else:
            acc0, acc1, m, l = self.attention_compute(ctx, model)
            red = ctx.page_tensor(AT_RED, Float32, cute.make_layout(cw * D))
            red[warp * D + 2 * lane] = acc0
            red[warp * D + 2 * lane + 1] = acc1
            consumer_sync(ctx)
            part = ctx.inst(W_PARTITION)
            parts = ctx.inst(W_N_PARTITIONS)
            fast = self.fast_single(model, ctx)
            a0 = Float32(0.0)
            a1 = Float32(0.0)
            if warp < G:
                # Warp h is quarter 0 of head h; sum quarters 0..3 in order.
                for qq in cutlass.range_constexpr(QUARTERS):
                    a0 = a0 + red[(warp + G * qq) * D + 2 * lane]
                    a1 = a1 + red[(warp + G * qq) * D + 2 * lane + 1]
                if fast == 0:
                    mine = model.attn_partial[(layer, kvh, b, part, None)]
                    mine[warp * D + 2 * lane] = a0
                    mine[warp * D + 2 * lane + 1] = a1
                    if lane == 0:
                        mine[G * D + 2 * warp] = m
                        mine[G * D + 2 * warp + 1] = l
            # Every consumer read of KV, RoPE constants, raw Q/K/V and the P.V page is
            # done: the storer may release them and append the current K/V row.
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
            mark0(ctx, AT_PARTIAL_WRITTEN)
            if fast == 1:
                # Single partition: this task holds the whole softmax.
                if warp < G:
                    model.attn_out[(b, (kvh * G + warp) * D + 2 * lane)] = (a0 / l).to(BFloat16)
                    model.attn_out[(b, (kvh * G + warp) * D + 2 * lane + 1)] = (a1 / l).to(BFloat16)
                consumer_sync(ctx)
                if warp == 0:
                    if lane == 0:
                        signal_add(model.bar, ctx.inst(W_FINAL_SIGNAL))
                    mark(ctx, SIGNAL)
            else:
                flag = self.winner_flag(ctx)
                consumer_sync(ctx)
                if warp == 0:
                    if lane == 0:
                        # Publish every head warp's partial (ordered before this lane by
                        # the CTA barrier) device-wide, then arrive; the last arriver merges.
                        cute.arch.fence_acq_rel_gpu()
                        flag[0] = arrive_last(model.bar, ctx.inst(W_SIG_BASE), parts)
                consumer_sync(ctx)
                mark0(ctx, AT_DECIDED)
                if flag[0] == 1:
                    if warp < G:
                        # Acquire side: lane 0 of warp 0 acquired every arrival; the CTA
                        # barrier orders it before these reads, which bypass L1.
                        cute.arch.fence_acq_rel_gpu()
                        m_all = Float32(-float("inf"))
                        for p in range(parts):
                            src = model.attn_partial[(layer, kvh, b, p, None)].iterator
                            m_p = cute.arch.load(src + G * D + 2 * warp, Float32, sem="acquire", scope="gpu")
                            m_all = cute.math.max(m_all, m_p)
                        denom = Float32(0.0)
                        o0 = Float32(0.0)
                        o1 = Float32(0.0)
                        for p in range(parts):
                            src = model.attn_partial[(layer, kvh, b, p, None)].iterator
                            m_p = cute.arch.load(src + G * D + 2 * warp, Float32, sem="acquire", scope="gpu")
                            l_p = cute.arch.load(src + G * D + 2 * warp + 1, Float32, sem="acquire", scope="gpu")
                            x0 = cute.arch.load(src + warp * D + 2 * lane, Float32, sem="acquire", scope="gpu")
                            x1 = cute.arch.load(src + warp * D + 2 * lane + 1, Float32, sem="acquire", scope="gpu")
                            # An empty partition (m = -inf, l = 0) contributes nothing.
                            f = Float32(0.0)
                            if m_p > Float32(-float("inf")):
                                f = cute.math.exp(m_p - m_all)
                            denom = denom + l_p * f
                            o0 = o0 + x0 * f
                            o1 = o1 + x1 * f
                        model.attn_out[(b, (kvh * G + warp) * D + 2 * lane)] = (o0 / denom).to(BFloat16)
                        model.attn_out[(b, (kvh * G + warp) * D + 2 * lane + 1)] = (o1 / denom).to(BFloat16)
                    consumer_sync(ctx)
                    if warp == 0:
                        mark(ctx, AT_MERGED)
                        if lane == 0:
                            signal_add(model.bar, ctx.inst(W_FINAL_SIGNAL))
                        mark(ctx, SIGNAL)
            cute.arch.sync_warp()
            mark(ctx, CONSUMER_MATH_END_BASE + warp)
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def attention_storer(self, ctx, model):
        """Page releases and the current K/V append; the consumers publish the output."""
        d, lane = self.dims, ctx.lane
        D, G = d.head_dim, d.gqa
        for lid in cutlass.range_constexpr(AT_UNUSED[0], AT_UNUSED[-1] + 1):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        page_wait(ctx, AT_RED, STORER)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        mark(ctx, STORE_BEGIN)
        # Every consumer read of KV, RoPE constants, raw Q/K/V and P.V precedes PARTIAL.
        for lid in cutlass.range_constexpr(AT_KV, AT_CONST + 1):
            page_release(ctx, lid, STORER)
        page_release(ctx, AT_RED, STORER)
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        if ctx.inst(W_PARTITION) == 0:
            raw = self.raw_bf16(ctx)
            row = b * self.max_seq_of(model) + model.pos[b]
            for i in cutlass.range_constexpr(D // 32):
                off = lane + 32 * i
                model.k_cache[(layer, kvh, row, off)] = raw[G * D + off]
                model.v_cache[(layer, kvh, row, off)] = raw[(G + 1) * D + off]
        page_release(ctx, AT_RAW, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        mark(ctx, STORE_END)
