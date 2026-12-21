"""Qwen3.5-4B full attention: GQA 4, head width 256, rotary width 64.

Four partitions per KV head stream eight history tokens per bank. All
contributors publish FP32 partials; the last arrival merges and gates them.
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.sync import arrive_last, signal_add, wait_header
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate import timing as tm
from ..instructions import (
    W_KV_HEAD, W_LAYER, W_PARTITION, W_FINAL_SIGNAL, PARTITIONS, partial_stride,
)
from .common import _bf
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL,
    KV_FULL0, KV_FREE0, MERGE_DECISION, MERGE_INPUT, NUM_PAGES,
    LOADER_COPY_BEGIN, LOADER_COPY_END, IMMUTABLE_BEGIN, IMMUTABLE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    mark, page_wait, page_release, kv_mark,
)

# Eight 256-element BF16 tokens fit a 6144-byte page.
KV_TOKENS = 8
PARTIAL_READY, PARTIAL_PUBLISHED, DECISION_PUBLISHED = 118, 119, 120
MERGE_COPY_BEGIN, MERGE_COPY_END = 121, 122
WINNER_METADATA = 123
# Pages: 0 current Q/gate/K/V; 1 norm/RoPE; 2..5 two KV banks;
# 6..8 stage 16 warp vectors; 9 output; 10..12 copied merge partials.
KV_BANK0, STAGE_FIRST, OUT_PAGE = 2, 6, 9
STAGE_PAGES = 3
MERGE_FIRST = 10


@dsl_user_op
def copy_kv_tile(dst, descriptor, token_group, head, barrier, *, loc=None, ip=None):
    llvm.inline_asm(
        None, [dst.toint().ir_value(), descriptor.toint().ir_value(), token_group.ir_value(),
               head.ir_value(), barrier.toint().ir_value()],
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[$0], [$1, {0, $2, $3}], [$4];",
        "r,l,r,r,r,~{memory}", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


class AttentionRoles:
    @cute.jit
    def load_current_qkv(self, ctx, model):
        """Wait on producer counters, then load this token's raw q/gate/k/v.

        qkv_out is laid out [q0, gate0, ..., q{H-1}, gate{H-1}, K..., V...], so
        KV head `h` owns the 2*gqa head-groups starting at 2*h*gqa.
        """
        d = self.dims
        D, G = d.head_dim, d.gqa
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, 0)
        kvh = ctx.inst(W_KV_HEAD)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            fence_dependency_global()
            mark(ctx, LOADER_COPY_BEGIN)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT), (2 * G + 2) * D * 2)
            # q and gate interleave: copy the whole 2*G*D span of this KV head.
            bulk_g2s(ctx.page_ptr(0, BFloat16),
                     model.qkv_out.iterator + kvh * 2 * G * D, 2 * G * D * 2, ctx.sem(SEM_INPUT))
            bulk_g2s(ctx.page_ptr(0, BFloat16) + 2 * G * D,
                     model.qkv_out.iterator + d.q_gate_dim + kvh * D, D * 2, ctx.sem(SEM_INPUT))
            bulk_g2s(ctx.page_ptr(0, BFloat16) + (2 * G + 1) * D,
                     model.qkv_out.iterator + d.q_gate_dim + d.kv_dim + kvh * D,
                     D * 2, ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        if ctx.lane == 0:
            mark(ctx, LOADER_COPY_END)

    @cute.jit
    def merge_winner_flag(self, ctx):
        """Slot-private flag, disjoint from the staged statistics."""
        return cute.make_tensor(ctx.scratch_ptr(Int32) + self.cfg.scratch_bytes // 4 - 1,
                                cute.make_layout(1))

    @cute.jit
    def split_partial_dependent_loader(self, ctx, model):
        self.load_current_qkv(ctx, model)
        cute.arch.mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.merge_winner_flag(ctx)
        if flag[0] == 1:
            stride = partial_stride(self.dims)
            nbytes = PARTITIONS * stride * 4
            npages = (nbytes + self.cfg.page_bytes - 1) // self.cfg.page_bytes
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                fence_dependency_global()
                mark(ctx, MERGE_COPY_BEGIN)
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MERGE_INPUT), nbytes)
                src = model.attn_partial[(self.full_slot(ctx.inst(W_LAYER)),
                                          ctx.inst(W_KV_HEAD), 0, None)]
                for lid in cutlass.range_constexpr(npages):
                    count = min(self.cfg.page_bytes, nbytes - lid * self.cfg.page_bytes)
                    if count > 0:
                        bulk_g2s(ctx.page_ptr(MERGE_FIRST + lid, Float32),
                                 src.iterator + lid * (self.cfg.page_bytes // 4),
                                 count, ctx.sem(MERGE_INPUT))
            cute.arch.mbarrier_wait(ctx.sem(MERGE_INPUT), 0)
            mark(ctx, MERGE_COPY_END)

    @cute.jit
    def split_partial_nondependent_loader(self, ctx, model):
        """Gather full history chunks; copy only valid tail rows."""
        d = self.dims
        D = d.head_dim
        layer, kvh, p = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), model.pos[0]
        slot = self.full_slot(layer)
        partition = ctx.inst(W_PARTITION)
        history_count = Int32(0)
        if p > partition:
            history_count = (p - 1 - partition) // PARTITIONS + 1
        # Acquire every nondependent-loader page before publishing SEM_WEIGHT.
        for lid in cutlass.range_constexpr(1, KV_BANK0 + 4):
            page_wait(ctx, lid, 1)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            mark(ctx, IMMUTABLE_BEGIN)
            # q_norm, k_norm (head_dim each) then cos, sin (rotary_dim each).
            cute.arch.mbarrier_arrive_and_expect_tx(
                ctx.sem(SEM_WEIGHT), (2 * D + 2 * d.rotary_dim) * 2)
            bulk_g2s(ctx.page_ptr(1, BFloat16), model.q_norm[(slot, None)].iterator,
                     D * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(ctx.page_ptr(1, BFloat16) + D, model.k_norm[(slot, None)].iterator,
                     D * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(ctx.page_ptr(1, BFloat16) + 2 * D, model.rope_cos[(p, None)].iterator,
                     d.rotary_dim * 2, ctx.sem(SEM_WEIGHT))
            bulk_g2s(ctx.page_ptr(1, BFloat16) + 2 * D + d.rotary_dim,
                     model.rope_sin[(p, None)].iterator, d.rotary_dim * 2, ctx.sem(SEM_WEIGHT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        chunks = (history_count + KV_TOKENS - 1) // KV_TOKENS
        for chunk in range(chunks):
            bank = chunk & 1
            phase = (chunk // 2) & 1
            if ctx.lane == 0:
                kv_mark(ctx, chunk, 0)
            if chunk >= 2:
                cute.arch.mbarrier_wait(ctx.sem(KV_FREE0 + bank), ((chunk // 2) - 1) & 1)
            if ctx.lane == 0:
                kv_mark(ctx, chunk, 1)
            count = Int32(KV_TOKENS)
            if history_count - chunk * KV_TOKENS < KV_TOKENS:
                count = history_count - chunk * KV_TOKENS
            fence_proxy_async()
            cute.arch.sync_warp()
            if ctx.lane == 0:
                kv_mark(ctx, chunk, 2)
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(KV_FULL0 + bank), count * D * 4)
            cute.arch.sync_warp()
            # Full banks use a strided tensor map. The tail copies only valid rows.
            if count == KV_TOKENS:
                if ctx.lane == 0:
                    head = slot * d.kv_heads + kvh
                    desc = model.kv_maps.iterator + partition * 128
                    copy_kv_tile(ctx.page_ptr(KV_BANK0 + 2 * bank, BFloat16),
                                 desc, chunk * KV_TOKENS, head, ctx.sem(KV_FULL0 + bank))
                    copy_kv_tile(ctx.page_ptr(KV_BANK0 + 1 + 2 * bank, BFloat16),
                                 desc + PARTITIONS * 128, chunk * KV_TOKENS, head, ctx.sem(KV_FULL0 + bank))
            else:
                if ctx.lane < count:
                    token = partition + (chunk * KV_TOKENS + ctx.lane) * PARTITIONS
                    bulk_g2s(ctx.page_ptr(KV_BANK0 + 2 * bank, BFloat16) + ctx.lane * D,
                             model.k_cache[(slot, kvh, token, None)].iterator,
                             D * 2, ctx.sem(KV_FULL0 + bank))
                    bulk_g2s(ctx.page_ptr(KV_BANK0 + 1 + 2 * bank, BFloat16) + ctx.lane * D,
                             model.v_cache[(slot, kvh, token, None)].iterator,
                             D * 2, ctx.sem(KV_FULL0 + bank))
            if chunk == 0 or chunk == chunks - 1:
                cute.arch.mbarrier_wait(ctx.sem(KV_FULL0 + bank), phase)
            cute.arch.sync_warp()
        if ctx.lane == 0:
            mark(ctx, IMMUTABLE_END)

    @cute.jit
    def qk_norm_rope(self, ctx, raw):
        """Warps 0..G: query head h -> scratch (FP32), K -> page 0 (BF16).

        head_dim 256 is 8 vectors of 32 lanes. RoPE covers only the first
        rotary_dim dims; within that prefix dim i pairs with i +- rotary_dim/2,
        and dims >= rotary_dim pass through unchanged.
        """
        d = self.dims
        D, G, R = d.head_dim, d.gqa, d.rotary_dim
        lane, warp = ctx.lane, ctx.warp
        const = ctx.page_tensor(1, BFloat16, cute.make_layout(2 * D + 2 * R))
        sc = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(G * D))
        half = R // 2
        for h in cutlass.range_constexpr(G + 1):
            if warp == h:
                is_q = h < G
                # Query head h starts at 2*h*D (its gate follows); K is after
                # all 2*G head-groups.
                base_in = 2 * h * D if h < G else 2 * G * D
                xs = []
                ss = Float32(0.0)
                for i in cutlass.range_constexpr(D // 32):
                    xv = raw[base_in + lane + 32 * i].to(Float32)
                    xs.append(xv)
                    ss = ss + xv * xv
                ss = cute.arch.warp_reduction_sum(ss)
                rstd = cute.math.rsqrt(ss / D + d.eps)
                ns = []
                for i in cutlass.range_constexpr(D // 32):
                    base = 0 if is_q else D
                    nw = const[base + lane + 32 * i].to(Float32)
                    # q_norm/k_norm are Qwen3_5RMSNorm: (1 + weight) in fp32,
                    # one bf16 cast at the end (the HF RMSNorm implementation).
                    ns.append(_bf(xs[i] * rstd * (Float32(1.0) + nw)))
                # RoPE covers dims [0, R). With R = 64 and 32 lanes, dim d sits
                # in vector d // 32 at lane d % 32, and its rotate_half partner
                # (d +- R/2 = d +- 32) is the OTHER rotary vector at the SAME
                # lane: vectors 0 and 1 pair up, so no shuffle is needed.
                rotary_vectors = R // 32
                for i in cutlass.range_constexpr(D // 32):
                    dim = lane + 32 * i
                    value = ns[i]
                    if cutlass.const_expr(i < rotary_vectors):
                        partner = ns[1 - i] if cutlass.const_expr(rotary_vectors == 2) else ns[i]
                        rot = -partner if cutlass.const_expr(i == 0) else partner
                        cos = const[2 * D + dim].to(Float32)
                        sin = const[2 * D + R + dim].to(Float32)
                        value = _bf(ns[i] * cos) + _bf(rot * sin)
                    o = value.to(BFloat16)
                    if cutlass.const_expr(is_q):
                        sc[h * D + dim] = o.to(Float32)
                    else:
                        raw[2 * G * D + dim] = o
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(ctx.sem(SEM_NORM))

    @cute.jit
    def online_update(self, qh, kp, vp, count, first, step: cutlass.Constexpr,
                      n: cutlass.Constexpr, m, s, acc, lane):
        """WHOLE WARP: online softmax over tokens first + step*j (j < n, < count).

        head_dim 256 means each lane owns 8 dims of the accumulator.
        """
        d = self.dims
        D = d.head_dim
        per = D // 32
        scores = []
        for j in cutlass.range_constexpr(n):
            t = first + step * j
            kptr = cute.make_ptr(BFloat16, (kp.iterator + t * D).toint(),
                                 cute.AddressSpace.smem, assumed_align=128)
            kg = cute.zipped_divide(cute.make_tensor(kptr, cute.make_layout(D)), (per,))
            kf = cute.make_fragment_like(kg[(None, lane)])
            cute.autovec_copy(kg[(None, lane)], kf)
            score = (qh * kf.load().to(Float32)).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
            score = cute.arch.warp_reduction_sum(score) * d.attn_scale
            valid = Float32(-float("inf"))
            if t < count:
                valid = score
            scores.append(valid)
        chunk_max = scores[0]
        for j in cutlass.range_constexpr(1, n):
            chunk_max = cute.math.max(chunk_max, scores[j])
        m_new = cute.math.max(m, chunk_max)
        corr = cute.math.exp(m - m_new)
        s = s * corr
        for i in cutlass.range_constexpr(per):
            acc[i] = acc[i] * corr
        for j in cutlass.range_constexpr(n):
            t = first + step * j
            if t < count:
                e = cute.math.exp(scores[j] - m_new)
                vptr = cute.make_ptr(BFloat16, (vp.iterator + t * D).toint(),
                                     cute.AddressSpace.smem, assumed_align=128)
                vg = cute.zipped_divide(cute.make_tensor(vptr, cute.make_layout(D)), (per,))
                vf = cute.make_fragment_like(vg[(None, lane)])
                cute.autovec_copy(vg[(None, lane)], vf)
                s = s + e
                for i in cutlass.range_constexpr(per):
                    acc[i] = acc[i] + e * vf[i].to(Float32)
        return m_new, s

    @cute.jit
    def split_partial_consumer(self, ctx, model):
        """Warp w owns query head w % G and token quarter w // G.

        With GQA 6 and 16 warps only 12 warps have work: 6 heads x 2 token
        quarters. Warps 12..15 stay inactive (`active` below) because a third
        quarter would need 18 warps, and every head still covers all KV_TOKENS
        through the two strided quarters.
        """
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, lane, warp = d.head_dim, d.gqa, ctx.lane, ctx.warp
        per = D // 32
        quarters = cw // G                       # 4 quarters for GQA 4
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT), 0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY), 0)
        if lane == 0:
            mark(ctx, CONSUMER_READY_BASE + warp)
        raw = ctx.page_tensor(0, BFloat16, cute.make_layout((2 * G + 2) * D))
        self.qk_norm_rope(ctx, raw)
        cute.arch.mbarrier_wait(ctx.sem(SEM_NORM), 0)
        head = warp % G
        quarter = warp // G
        qg = cute.zipped_divide(cute.make_tensor(ctx.scratch_ptr(Float32) + head * D,
                                                cute.make_layout(D)), (per,))
        qf = cute.make_fragment_like(qg[(None, lane)])
        cute.autovec_copy(qg[(None, lane)], qf)
        qh = qf.load()
        partition = ctx.inst(W_PARTITION)
        m = Float32(-float("inf"))
        s = Float32(0.0)
        acc = cute.make_rmem_tensor((per,), Float32)
        for i in cutlass.range_constexpr(per):
            acc[i] = Float32(0.0)
        p = model.pos[0]
        history_count = Int32(0)
        if p > partition:
            history_count = (p - 1 - partition) // PARTITIONS + 1
        active = warp < quarters * G
        for chunk in range((history_count + KV_TOKENS - 1) // KV_TOKENS):
            bank = chunk & 1
            phase = (chunk // 2) & 1
            cute.arch.mbarrier_wait(ctx.sem(KV_FULL0 + bank), phase)
            count = Int32(KV_TOKENS)
            if history_count - chunk * KV_TOKENS < KV_TOKENS:
                count = history_count - chunk * KV_TOKENS
            kp = ctx.page_tensor(KV_BANK0 + 2 * bank, BFloat16,
                                 cute.make_layout(KV_TOKENS * D))
            vp = ctx.page_tensor(KV_BANK0 + 1 + 2 * bank, BFloat16,
                                 cute.make_layout(KV_TOKENS * D))
            if active:
                if quarter < count:
                    m, s = self.online_update(qh, kp, vp, count, quarter, quarters,
                                              KV_TOKENS // quarters, m, s, acc, lane)
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0 + bank))
        # The current token (normalised K and raw V in page 0).
        if active:
            if partition == p % PARTITIONS and quarter == 0:
                current = cute.make_tensor(raw.iterator + 2 * G * D, cute.make_layout(2 * D))
                m, s = self.online_update(qh, current,
                                          cute.make_tensor(raw.iterator + (2 * G + 1) * D,
                                                           cute.make_layout(D)),
                                          Int32(1), Int32(0), 1, 1, m, s, acc, lane)
        # Stage the per-quarter states, then merge them per head.
        for lid in cutlass.range_constexpr(STAGE_FIRST, STAGE_FIRST + STAGE_PAGES):
            ctx.wait_page(lid)
        stats = cute.make_tensor(ctx.scratch_ptr(Float32) + G * D, cute.make_layout(2 * cw))
        for i in cutlass.range_constexpr(per):
            self.stage_write(ctx, warp * D + lane * per + i, acc[i])
        if lane == 0:
            stats[2 * warp] = m
            stats[2 * warp + 1] = s
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * cw)
        # Warp w merges head w % G over the quarters, dims [per*lane, +per).
        if active:
            m_all = Float32(-float("inf"))
            for k in cutlass.range_constexpr(quarters):
                m_all = cute.math.max(m_all, stats[2 * (head + G * k)])
            s_all = Float32(0.0)
            outs = cute.make_rmem_tensor((per,), Float32)
            for i in cutlass.range_constexpr(per):
                outs[i] = Float32(0.0)
            for k in cutlass.range_constexpr(quarters):
                m_k = stats[2 * (head + G * k)]
                f = Float32(0.0)
                if m_k > Float32(-float("inf")):
                    f = cute.math.exp(m_k - m_all)
                if quarter == 0:
                    s_all = s_all + stats[2 * (head + G * k) + 1] * f
                for i in cutlass.range_constexpr(per):
                    outs[i] = outs[i] + self.stage_read(
                        ctx, (head + G * k) * D + lane * per + i) * f
            if quarter == 0:
                output = ctx.page_tensor(OUT_PAGE, Float32,
                                         cute.make_layout(partial_stride(d)))
                for i in cutlass.range_constexpr(per):
                    output[head * D + lane * per + i] = outs[i]
                if lane == 0:
                    output[G * D + 2 * head] = m_all
                    output[G * D + 2 * head + 1] = s_all
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        cute.arch.mbarrier_wait(ctx.sem(MERGE_DECISION), 0)
        flag = self.merge_winner_flag(ctx)
        if flag[0] == 1:
            cute.arch.mbarrier_wait(ctx.sem(MERGE_INPUT), 0)
            self.collective_merge_consumer(ctx, model)
        cute.arch.sync_warp()
        if lane == 0:
            mark(ctx, CONSUMER_MATH_END_BASE + warp)
            cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def split_partial_storer(self, ctx, model):
        """Publish a partial; only the last arrival stores the gated merged head."""
        d, lane = self.dims, ctx.lane
        D, G = d.head_dim, d.gqa
        slot = self.full_slot(ctx.inst(W_LAYER))
        stride = partial_stride(d)
        npages = (PARTITIONS * stride * 4 + self.cfg.page_bytes - 1) // self.cfg.page_bytes
        for lid in cutlass.range_constexpr(MERGE_FIRST + npages, NUM_PAGES):
            page_wait(ctx, lid, 2)
            page_release(ctx, lid, 2)
        # Acquire these even for a losing partition: every generation must
        # return every page, and the winning loader starts after our decision.
        for lid in cutlass.range_constexpr(MERGE_FIRST, MERGE_FIRST + npages):
            page_wait(ctx, lid, 2)
        for lid in cutlass.range_constexpr(STAGE_FIRST, STAGE_FIRST + STAGE_PAGES):
            page_wait(ctx, lid, 2)
        page_wait(ctx, OUT_PAGE, 2)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL), 0)
        for lid in cutlass.range_constexpr(STAGE_FIRST, STAGE_FIRST + STAGE_PAGES):
            page_release(ctx, lid, 2)
        mark(ctx, PARTIAL_READY)
        mark(ctx, STORE_BEGIN)
        layer, kvh, p = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), model.pos[0]
        raw = ctx.page_tensor(0, BFloat16, cute.make_layout((2 * G + 2) * D))
        partition = ctx.inst(W_PARTITION)
        output = ctx.page_tensor(OUT_PAGE, Float32, cute.make_layout(stride))
        for i in cutlass.range_constexpr((stride + 31) // 32):
            off = lane + 32 * i
            if off < stride:
                value = Float32(0.0)
                if off < G * D + 2 * G:
                    value = output[off]
                model.attn_partial[(slot, kvh, partition, off)] = value
        if partition == p % PARTITIONS:
            for i in cutlass.range_constexpr(D // 32):
                off = lane + 32 * i
                model.k_cache[(slot, kvh, p, off)] = raw[2 * G * D + off]
                model.v_cache[(slot, kvh, p, off)] = raw[(2 * G + 1) * D + off]
        cute.arch.sync_warp()
        flag = self.merge_winner_flag(ctx)
        if lane == 0:
            mark(ctx, PARTIAL_PUBLISHED)
            winner = arrive_last(model.bar, ctx.inst(W_SIG_BASE), PARTITIONS)
            flag[0] = winner
            if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
                ctx.record_value(WINNER_METADATA, winner)
            mark(ctx, DECISION_PUBLISHED)
            cute.arch.mbarrier_arrive(ctx.sem(MERGE_DECISION))
        cute.arch.sync_warp()
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE), 0)
        if flag[0] == 1:
            # The merged heads are in OUT_PAGE as bf16; apply the output gate.
            merged = ctx.page_tensor(OUT_PAGE, BFloat16, cute.make_layout(G * D))
            for h in cutlass.range_constexpr(G):
                for i in cutlass.range_constexpr(D // 32):
                    off = lane + 32 * i
                    gate = raw[(2 * h + 1) * D + off].to(Float32)
                    sig = Float32(1.0) / (Float32(1.0) + cute.math.exp(-gate))
                    value = merged[h * D + off].to(Float32)
                    model.attn_out[(kvh * G + h) * D + off] = _bf(value * sig).to(BFloat16)
            cute.arch.sync_warp()
            if lane == 0:
                signal_add(model.bar, ctx.inst(W_FINAL_SIGNAL))
                mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
        for lid in cutlass.range_constexpr(0, MERGE_FIRST + npages):
            if cutlass.const_expr(lid < STAGE_FIRST or lid >= STAGE_FIRST + STAGE_PAGES):
                page_release(ctx, lid, 2)

    @cute.jit
    def stage_write(self, ctx, flat_index, value):
        """Write one fp32 of the consumer staging area, which spans STAGE_PAGES."""
        per_page = self.cfg.page_bytes // 4
        page = ctx.page_tensor(STAGE_FIRST + flat_index // per_page, Float32,
                               cute.make_layout(per_page))
        page[flat_index % per_page] = value

    @cute.jit
    def stage_read(self, ctx, flat_index):
        per_page = self.cfg.page_bytes // 4
        page = ctx.page_tensor(STAGE_FIRST + flat_index // per_page, Float32,
                               cute.make_layout(per_page))
        return page[flat_index % per_page]

    @cute.jit
    def split_reduce_value(self, ctx, flat_index):
        """Read a staged partial without linearising across permuted pages."""
        page_elements = self.cfg.page_bytes // 4
        page = ctx.page_tensor(MERGE_FIRST + flat_index // page_elements, Float32,
                               cute.make_layout(page_elements))
        return page[flat_index % page_elements]

    @cute.jit
    def collective_merge_consumer(self, ctx, model):
        """Merge the 16 partition partials read in place from pages MERGE_FIRST...

        head_dim 256 over 16 warps: warp w merges head w % G and covers the
        dims in strides of 32 (per = 8 values per lane), accumulating over the
        partitions in partition order.
        """
        d, cw = self.dims, self.cfg.consumer_warps
        D, G, warp, lane = d.head_dim, d.gqa, ctx.warp, ctx.lane
        per = D // 32
        stride = partial_stride(d)
        if warp < G:
            h = warp
            part = lane % PARTITIONS
            m_p = self.split_reduce_value(ctx, part * stride + G * D + 2 * h)
            s_p = self.split_reduce_value(ctx, part * stride + G * D + 2 * h + 1)
            m_all = cute.arch.warp_reduction_max(m_p, threads_in_group=PARTITIONS)
            f_p = cute.math.exp(m_p - m_all)
            w_p = s_p * f_p
            denom = Float32(0.0)
            for w in cutlass.range_constexpr(PARTITIONS):
                denom = denom + cute.arch.shuffle_sync(w_p, w)
            output = ctx.page_tensor(OUT_PAGE, BFloat16, cute.make_layout(G * D))
            for i in cutlass.range_constexpr(per):
                dim = lane * per + i
                out = Float32(0.0)
                for w in cutlass.range_constexpr(PARTITIONS):
                    f = cute.arch.shuffle_sync(f_p, w)
                    out = out + self.split_reduce_value(ctx, w * stride + h * D + dim) * f
                output[h * D + dim] = (out / denom).to(BFloat16)
        cute.arch.sync_warp()
