"""Llama-3.1-8B batch8 attention: one task per (layer, kv_head, request, partition).

Histories of at most FAST_HISTORY tokens run in partition 0 alone: it writes
attn_out directly, the other partitions are empty tasks that only run the page
protocol. Longer histories split: partition q owns the q-th block counted from
the newest end, so partition 0 holds the newest tokens and always the current
token, whose raw Q/K/V are dependent inputs; its storer appends the
normalised/rotated K and raw V row. History is immutable during the step and is
streamed through two 32-token K/V banks (8 KiB each) by the nondependent loader.

Warp 0 applies RoPE (rotate_half) to the raw q/k with the BF16 rounding points
of batch1; Llama has no per-head q/k norm. Scores: each 16-lane half of a warp owns one
token (8 dims per lane), so a warp scores 2 tokens x 4 heads per bank with four
butterfly steps per head. Softmax and P.V: warp w serves head h = w % 4 and the
w // 4-th quarter (8 tokens) of every bank; the four warps of a head compute the
same running max and denominator from the same scores, and each accumulates P.V
over its own tokens (4 dims per lane). Quarters are summed in fixed order.

Merge in the consumers: head warps write the partial to GMEM, one lane fences
and arrives on the (kv head, request) counter, and the last arriver's head warps
read every partial back (one acquire fence, then independent .cg loads), merge
in fixed partition order and publish attn_out.

Pages: 0..3 KV banks (K0, V0, K1, V1), 4 RoPE constants, 5 raw Q/K/V,
6 per-warp P.V partials, 7..10 unused.
Scratch: rotated Q (fp32 [G, D]), two banks of scores (fp32 [2, G, 32]), winner flag.
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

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


FAST_HISTORY = 256      # pos <= this: partition 0 alone, no merge
KV_TOKENS = 32          # tokens per bank: 32 x 128 dims x 2 B = one 8 KiB page
GROUP = 16              # lanes per scored token (16 lanes x 8 dims = head_dim 128)
DPL = 8                 # dims per lane in the score phase
QUARTERS = 4            # token quarters of a bank per head
QUARTER_TOKENS = KV_TOKENS // QUARTERS
VPL = 4                 # dims per lane in the P.V phase (32 lanes x 4 = 128)

AT_ROPE_DONE, AT_C0_SCORES, AT_HISTORY_DONE, AT_PARTIAL_WRITTEN = 112, 113, 114, 115


@cute.jit
def mark0(ctx, word):
    if ctx.warp == 0:
        mark(ctx, word)


class AttentionRoles:
    def init_attention(self, cfg, dims):
        D, G = dims.head_dim, dims.gqa
        cw = cfg.consumer_warps
        assert D == 128 and G == 4 and G * QUARTERS == cw
        assert KV_TOKENS * D * 2 == cfg.page_bytes
        assert GROUP * DPL == D and (32 // GROUP) * cw == KV_TOKENS and 32 * VPL == D
        assert KV_TOKENS == 32                     # one score per lane per bank
        assert (G * D + 2 * G * KV_TOKENS) * 4 <= cfg.scratch_bytes - 4
        assert cw * D * 4 <= cfg.page_bytes        # per-warp P.V partials, page 6
        assert 4 * D * 2 <= cfg.page_bytes and (G + 2) * D * 2 <= cfg.page_bytes
        assert partial_stride(dims) >= G * D + 2 * G and PARTITIONS <= 32
        assert AT_UNUSED == (7, 8, 9, 10)

    @cute.jit
    def history_range(self, ctx, model):
        """(first token, count) of this partition's immutable history (see the module doc)."""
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
        return cute.make_tensor(ctx.scratch_ptr(Int32) + self.cfg.scratch_bytes // 4 - 1,
                                cute.make_layout(1))

    @cute.jit
    def max_seq_of(self, model):
        return cute.size(model.k_cache, mode=[2]) // BATCH

    @cute.jit
    def kv_row(self, cache: cute.Tensor, layer, kvh, row):
        """GMEM address of cache[layer, kvh, row, 0], computed in 64 bits.

        The KV cache passes 2^31 elements at ctx8192 for this model (36 x 8 x
        8 x 8272 x 128); CuTe's slice offset for runtime Int32 indices wraps
        there (measured: tmp/overnight-20261110/qwen4b/slice_addr_probe.py).
        """
        d = self.dims
        rows = Int64(cute.size(cache, mode=[2]))
        elem = ((Int64(layer) * d.kv_heads + Int64(kvh)) * rows + Int64(row)) * d.head_dim
        return cute.make_ptr(BFloat16, cache.iterator.toint() + elem * 2, cute.AddressSpace.gmem,
                             assumed_align=16)

    @cute.jit
    def attention_dependent_loader(self, ctx, model):
        """Wait for this head's Q/K/V tiles, load the request's raw current Q/K/V."""
        d = self.dims
        D, G = d.head_dim, d.gqa
        kvh, b = ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        if self.empty_task(ctx, model) == 1:
            # Acquire before INPUT: the storer releases AT_RAW only after every
            # consumer arrives PARTIAL, and the consumers wait for INPUT first.
            page_wait(ctx, AT_RAW, LOADER)
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_INPUT))
        else:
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
            # Same ordering as the dependent loader for the KV and constant pages.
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
            # Both lanes address dense rows. Compute their starting addresses
            # once for the partition before streaming contiguous history banks.
            history = self.kv_row(model.k_cache, layer, kvh, base + first)
            if ctx.lane == 1:
                history = self.kv_row(model.v_cache, layer, kvh, base + first)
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
                cute.arch.sync_warp()
                if ctx.lane < 2:
                    dst = ctx.page_ptr(AT_KV + 2 * bank + ctx.lane, BFloat16)
                    bulk_g2s(dst, history + chunk * (KV_TOKENS * D),
                                  n * D * 2, ctx.sem(KV_FULL0 + bank), cache_policy="evict_first")
                # No wait on KV_FULL here: both banks stay in flight. The consumers
                # wait on FULL; bank reuse waits on FREE above.
            cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
            mark(ctx, IMMUTABLE_END)

    @cute.jit
    def group_dot(self, qh, kf):
        """Dot of this lane's 8 q dims with 8 k dims, summed over the 16-lane group."""
        v = (qh * kf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=8)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=4)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=2)
        v = v + cute.arch.shuffle_sync_bfly(v, offset=1)
        return v

    @cute.jit
    def load8(self, smem_ptr, dtype):
        """Eight consecutive elements (16 B for bf16, 32 B for fp32) of an SMEM row."""
        align = 16 if dtype is BFloat16 else 32
        ptr = cute.make_ptr(dtype, smem_ptr.toint(), cute.AddressSpace.smem, assumed_align=align)
        src = cute.make_tensor(ptr, cute.make_layout(DPL))
        f = cute.make_fragment_like(src)
        cute.autovec_copy(src, f)
        return f

    @cute.jit
    def load4(self, smem_ptr):
        ptr = cute.make_ptr(BFloat16, smem_ptr.toint(), cute.AddressSpace.smem, assumed_align=8)
        src = cute.make_tensor(ptr, cute.make_layout(VPL))
        f = cute.make_fragment_like(src)
        cute.autovec_copy(src, f)
        return f

    @cute.jit
    def attention_compute(self, ctx, model):
        """q/k norm + RoPE, history scores/softmax/P.V and the current token."""
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        raw = ctx.page_tensor(AT_RAW, BFloat16, cute.make_layout((G + 2) * D))
        const = ctx.page_tensor(AT_CONST, BFloat16, cute.make_layout(2 * D))
        q_scratch = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(G * D))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        # Warp 0: HF RoPE (rotate_half, half = 64) on the raw q/k, BF16 rounding points
        # as in batch1; Llama has no per-head q/k norm.
        if warp == 0:
            for h in cutlass.range_constexpr(G + 1):
                is_q = h < G
                xs = []
                for i in cutlass.range_constexpr(4):
                    xs.append(raw[h * D + lane + 32 * i].to(Float32))
                for i in cutlass.range_constexpr(4):
                    rot = -xs[i + 2] if i < 2 else xs[i - 2]
                    cos = const[lane + 32 * i].to(Float32)
                    sin = const[D + lane + 32 * i].to(Float32)
                    o = (round_bf16(xs[i] * cos) + round_bf16(rot * sin)).to(BFloat16)
                    if cutlass.const_expr(is_q):
                        q_scratch[h * D + lane + 32 * i] = o.to(Float32)
                    else:
                        raw[G * D + lane + 32 * i] = o
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_ACT), 0)
        mark0(ctx, AT_ROPE_DONE)
        sub = lane % GROUP
        qs = []
        for h in cutlass.range_constexpr(G):
            qs.append(self.load8(ctx.scratch_ptr(Float32) + h * D + DPL * sub, Float32).load())
        head = warp % G
        quarter = warp // G
        m = Float32(-float("inf"))
        s = Float32(0.0)
        acc = cute.make_rmem_tensor((VPL,), Float32)
        for i in cutlass.range_constexpr(VPL):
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
            # Scores: token 2 w + lane // 16, dims 8 (lane % 16) .. + 8. Rows past n hold
            # stale bytes; every lane still joins the shuffles, only valid rows are written.
            t = (32 // GROUP) * warp + lane // GROUP
            kf = self.load8(kp.iterator + t * D + DPL * sub, BFloat16).load().to(Float32)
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
            score_lane = Float32(-float("inf"))
            if lane < n:
                score_lane = scores[(bank * G + head) * KV_TOKENS + lane]
            m_new = cute.math.max(m, cute.arch.warp_reduction_max(score_lane))
            corr = cute.math.exp(m - m_new)
            e_lane = Float32(0.0)
            if lane < n:
                e_lane = cute.math.exp(score_lane - m_new)
            s = s * corr + cute.arch.warp_reduction_sum(e_lane)
            for i in cutlass.range_constexpr(VPL):
                acc[i] = acc[i] * corr
            first_t = QUARTER_TOKENS * quarter
            for j in cutlass.range_constexpr(QUARTER_TOKENS):
                e = cute.arch.shuffle_sync(e_lane, first_t + j)
                if first_t + j < n:
                    vf = self.load4(vp.iterator + (first_t + j) * D + VPL * lane)
                    for i in cutlass.range_constexpr(VPL):
                        acc[i] = acc[i] + e * vf[i].to(Float32)
            m = m_new
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0 + bank))
        mark0(ctx, AT_HISTORY_DONE)
        # Partition 0 appends the current token after its newest history. All four
        # warps of a head update (m, s); only quarter 0 adds the current V.
        if ctx.inst(W_PARTITION) == 0:
            kc = self.load8(raw.iterator + G * D + DPL * sub, BFloat16).load().to(Float32)
            score = Float32(0.0)
            for h in cutlass.range_constexpr(G):
                s_h = self.group_dot(qs[h], kc)
                if head == h:
                    score = s_h
            score = score * d.attn_scale
            m_new = cute.math.max(m, score)
            corr = cute.math.exp(m - m_new)
            e = cute.math.exp(score - m_new)
            s = s * corr + e
            for i in cutlass.range_constexpr(VPL):
                acc[i] = acc[i] * corr
            if quarter == 0:
                vc = self.load4(raw.iterator + (G + 1) * D + VPL * lane)
                for i in cutlass.range_constexpr(VPL):
                    acc[i] = acc[i] + e * vc[i].to(Float32)
            m = m_new
        return acc, m, s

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
            acc, m, s = self.attention_compute(ctx, model)
            red = ctx.page_tensor(AT_RED, Float32, cute.make_layout(cw * D))
            for i in cutlass.range_constexpr(VPL):
                red[warp * D + VPL * lane + i] = acc[i]
            consumer_sync(ctx)
            part, parts = ctx.inst(W_PARTITION), ctx.inst(W_N_PARTITIONS)
            fast = self.fast_single(model, ctx)
            a = cute.make_rmem_tensor((VPL,), Float32)
            for i in cutlass.range_constexpr(VPL):
                a[i] = Float32(0.0)
            if warp < G:
                # Warp h is quarter 0 of head h; sum quarters 0..3 in order.
                for qq in cutlass.range_constexpr(QUARTERS):
                    for i in cutlass.range_constexpr(VPL):
                        a[i] = a[i] + red[(warp + G * qq) * D + VPL * lane + i]
                if fast == 0:
                    mine = model.attn_partial[(layer, kvh, b, part, None)]
                    for i in cutlass.range_constexpr(VPL):
                        mine[warp * D + VPL * lane + i] = a[i]
                    if lane == 0:
                        mine[G * D + 2 * warp] = m
                        mine[G * D + 2 * warp + 1] = s
            # Every consumer read of KV, constants, raw Q/K/V and the P.V page is
            # done: the storer may release them and append the current K/V row.
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
            mark0(ctx, AT_PARTIAL_WRITTEN)
            if fast == 1:
                if warp < G:
                    for i in cutlass.range_constexpr(VPL):
                        model.attn_out[(b, (kvh * G + warp) * D + VPL * lane + i)] = (a[i] / s).to(BFloat16)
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
                if flag[0] == 1:
                    if warp < G:
                        self.merge_head_gmem(ctx, model, warp)
                    consumer_sync(ctx)
                    if warp == 0:
                        if lane == 0:
                            signal_add(model.bar, ctx.inst(W_FINAL_SIGNAL))
                        mark(ctx, SIGNAL)
            cute.arch.sync_warp()
            mark(ctx, CONSUMER_MATH_END_BASE + warp)
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def merge_head_gmem(self, ctx, model, h):
        """WHOLE WARP: combine all partitions' (m, s, acc) of q head h in fixed order.

        Lane 0 of warp 0 acquired every arrival and the CTA barrier orders that
        before this warp; one gpu-scope fence, then independent L1-bypassing (.cg)
        loads, all issued before any is consumed.
        """
        d = self.dims
        D, G, lane = d.head_dim, d.gqa, ctx.lane
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        cute.arch.fence_acq_rel_gpu()
        ms, ss, xs = [], [], []
        for p in cutlass.range_constexpr(PARTITIONS):
            src = model.attn_partial[(layer, kvh, b, p, None)].iterator
            ms.append(cute.arch.load(src + G * D + 2 * h, Float32, cop="cg"))
            ss.append(cute.arch.load(src + G * D + 2 * h + 1, Float32, cop="cg"))
            xs.append([cute.arch.load(src + h * D + VPL * lane + i, Float32, cop="cg")
                       for i in range(VPL)])
        m_all = Float32(-float("inf"))
        for p in cutlass.range_constexpr(PARTITIONS):
            m_all = cute.math.max(m_all, ms[p])
        denom = Float32(0.0)
        out = [Float32(0.0) for _ in range(VPL)]
        for p in cutlass.range_constexpr(PARTITIONS):
            # An empty partition (m = -inf, s = 0) contributes nothing.
            f = Float32(0.0)
            if ms[p] > Float32(-float("inf")):
                f = cute.math.exp(ms[p] - m_all)
            denom = denom + ss[p] * f
            for i in cutlass.range_constexpr(VPL):
                out[i] = out[i] + xs[p][i] * f
        for i in cutlass.range_constexpr(VPL):
            model.attn_out[(b, (kvh * G + h) * D + VPL * lane + i)] = (out[i] / denom).to(BFloat16)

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
        # Every consumer read of KV, constants, raw Q/K/V and P.V precedes PARTIAL.
        for lid in cutlass.range_constexpr(AT_KV, AT_CONST + 1):
            page_release(ctx, lid, STORER)
        page_release(ctx, AT_RED, STORER)
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        if ctx.inst(W_PARTITION) == 0:
            raw = ctx.page_tensor(AT_RAW, BFloat16, cute.make_layout((G + 2) * D))
            row = b * self.max_seq_of(model) + model.pos[b]
            krow = cute.make_tensor(self.kv_row(model.k_cache, layer, kvh, row), cute.make_layout(D))
            vrow = cute.make_tensor(self.kv_row(model.v_cache, layer, kvh, row), cute.make_layout(D))
            for i in cutlass.range_constexpr(D // 32):
                off = lane + 32 * i
                krow[off] = raw[G * D + off]
                vrow[off] = raw[(G + 1) * D + off]
        page_release(ctx, AT_RAW, STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        mark(ctx, STORE_END)
