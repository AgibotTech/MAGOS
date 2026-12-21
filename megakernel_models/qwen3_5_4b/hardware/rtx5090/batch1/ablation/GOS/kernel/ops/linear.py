"""Width-four causal convolution and gated-delta recurrent updates.

Conv accumulates FP32 taps then rounds to BF16 before SiLU. Recurrent state
stays FP32; projection, beta, output and gated-norm BF16 boundaries follow
the pinned Transformers implementation. Each state task updates one quarter of a value head.
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import arrive_last, signal_add, signal_tile, wait_header
from ..instructions import STATE_SHARDS, W_CHUNK, W_PUBLISH, CONV_ROWS, W_HEAD, W_LAYER, W_START
from .common import _bf
from .events import (
    LIN_INPUT, LIN_CONST, LIN_DONE, LIN_SEMAPHORES, SCRATCH_LIN,
    NUM_PAGES, CONV_BEGIN, CONV_END, STATE_BEGIN, STATE_END,
    STORE_BEGIN, STORE_END, SIGNAL, CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release,
)

COLS_PER_WARP = 8        # value columns of the state owned by one consumer warp


class LinearRoles:
    @cute.jit
    def linear_init(self, ctx):
        cute.arch.mbarrier_init(ctx.sem(LIN_INPUT), 1)
        cute.arch.mbarrier_init(ctx.sem(LIN_CONST), 1)
        cute.arch.mbarrier_init(ctx.sem(LIN_DONE), self.cfg.consumer_warps)
        return Int32(LIN_SEMAPHORES)

    # ---- conv ---------------------------------------------------------- #
    @cute.jit
    def conv_dependent_loader(self, ctx, model):
        """This token's [q;k;v] channels, after the input projections published."""
        block = ctx.inst(W_START)
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, LOADER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            fence_dependency_global()
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_INPUT), CONV_ROWS * 2)
            bulk_g2s(ctx.page_ptr(0, BFloat16), model.lin_qkv.iterator + block * CONV_ROWS,
                     CONV_ROWS * 2, ctx.sem(LIN_INPUT))

    @cute.jit
    def conv_nondependent_loader(self, ctx, model):
        """The conv taps and this layer's conv window: no activation dependency."""
        d = self.dims
        layer, block = ctx.inst(W_LAYER), ctx.inst(W_START)
        slot = self.linear_slot(layer)
        page_wait(ctx, 1, LAUNCHER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            taps = CONV_ROWS * d.conv_kernel * 2
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_CONST), 2 * taps)
            bulk_g2s(ctx.page_ptr(1, BFloat16),
                     model.w_conv[(slot, block * CONV_ROWS, 0, None)].iterator,
                     taps, ctx.sem(LIN_CONST))
            bulk_g2s(ctx.page_ptr(1, BFloat16) + CONV_ROWS * d.conv_kernel,
                     model.conv_state[(slot, block * CONV_ROWS, None)].iterator,
                     taps, ctx.sem(LIN_CONST))

    @cute.jit
    def conv_consumer(self, ctx, model):
        """Shift the BF16 window; accumulate taps in FP32, round, then SiLU."""
        d = self.dims
        warp, lane = ctx.warp, ctx.lane
        cute.arch.mbarrier_wait(ctx.sem(LIN_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(LIN_CONST), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        if warp == 0:
            mark(ctx, CONV_BEGIN)
        token = ctx.page_tensor(0, BFloat16, cute.make_layout(CONV_ROWS))
        const = ctx.page_tensor(1, BFloat16, cute.make_layout(2 * CONV_ROWS * d.conv_kernel))
        scratch = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_LIN // 2,
                                   cute.make_layout(2 * CONV_ROWS * d.conv_kernel))
        per = CONV_ROWS // self.cfg.consumer_warps
        for i in cutlass.range_constexpr(per):
            channel = warp * per + i
            if lane < d.conv_kernel:
                # window = [old[1:], token]; both halves live in page 1.
                old = const[CONV_ROWS * d.conv_kernel + channel * d.conv_kernel + lane]
                nxt = token[channel]
                value = old
                if lane + 1 < d.conv_kernel:
                    value = const[CONV_ROWS * d.conv_kernel + channel * d.conv_kernel + lane + 1]
                else:
                    value = nxt
                scratch[channel * d.conv_kernel + lane] = value
        cute.arch.sync_warp()
        for i in cutlass.range_constexpr(per):
            channel = warp * per + i
            if lane == 0:
                # The RTX 5090 HF conv1d uses FP32 accumulation followed by
                # one BF16 cast, then SiLU on that rounded convolution output.
                acc = Float32(0.0)
                for t in cutlass.range_constexpr(d.conv_kernel):
                    acc = acc + (scratch[channel * d.conv_kernel + t].to(Float32)
                                 * const[channel * d.conv_kernel + t].to(Float32))
                x = _bf(acc)
                scratch[CONV_ROWS * d.conv_kernel + channel] = \
                    (x / (Float32(1.0) + cute.math.exp(-x))).to(BFloat16)
        cute.arch.sync_warp()
        if warp == 0:
            mark(ctx, CONV_END)
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(LIN_DONE))

    @cute.jit
    def conv_storer(self, ctx, model):
        """Publish the activated channels and the advanced window."""
        d = self.dims
        lane, layer, block = ctx.lane, ctx.inst(W_LAYER), ctx.inst(W_START)
        slot = self.linear_slot(layer)
        for lid in cutlass.range_constexpr(2, NUM_PAGES):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(LIN_DONE), 0)
        mark(ctx, STORE_BEGIN)
        scratch = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_LIN // 2,
                                   cute.make_layout(2 * CONV_ROWS * d.conv_kernel))
        for i in cutlass.range_constexpr(CONV_ROWS // 32):
            channel = lane + 32 * i
            model.lin_conv_out[block * CONV_ROWS + channel] = \
                scratch[CONV_ROWS * d.conv_kernel + channel]
            for t in cutlass.range_constexpr(d.conv_kernel):
                model.conv_state[(slot, block * CONV_ROWS + channel, t)] = \
                    scratch[channel * d.conv_kernel + t]
        cute.arch.sync_warp()
        if lane == 0:
            signal_tile(ctx, model.bar, block)
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
        page_release(ctx, 0, STORER)
        page_release(ctx, 1, STORER)

    # ---- delta-rule state ----------------------------------------------- #
    @cute.jit
    def state_dependent_loader(self, ctx, model):
        """This head's q/k/v slices of the conv output, and the input vector.

        q and k belong to key head `head // linear_gqa`; v is this head's own.
        """
        d = self.dims
        head = ctx.inst(W_HEAD)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, LOADER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            fence_dependency_global()
            key_head = head // d.linear_gqa
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_INPUT), (2 * hk + hv) * 2)
            bulk_g2s(ctx.page_ptr(0, BFloat16),
                     model.lin_conv_out.iterator + key_head * hk, hk * 2, ctx.sem(LIN_INPUT))
            bulk_g2s(ctx.page_ptr(0, BFloat16) + hk,
                     model.lin_conv_out.iterator + d.linear_key_dim + key_head * hk,
                     hk * 2, ctx.sem(LIN_INPUT))
            bulk_g2s(ctx.page_ptr(0, BFloat16) + 2 * hk,
                     model.lin_conv_out.iterator + 2 * d.linear_key_dim + head * hv,
                     hv * 2, ctx.sem(LIN_INPUT))

    @cute.jit
    def state_nondependent_loader(self, ctx, model):
        """Return unused pages early; state columns stream directly to consumers."""
        for lid in cutlass.range_constexpr(1, 1 + self.state_pages):
            page_wait(ctx, lid, LAUNCHER)
            page_release(ctx, lid, LAUNCHER)

    @cute.jit
    def state_consumer(self, ctx, model):
        """Contiguous 32-column loads with four key-row shards per column."""
        d = self.dims
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        lane, warp = ctx.lane, ctx.warp
        width = hv // STATE_SHARDS
        warps_per_shard = width // 32
        shards = self.cfg.consumer_warps // warps_per_shard
        rows = hk // shards
        col = (warp % warps_per_shard) * 32 + lane
        global_col = ctx.inst(W_CHUNK) * width + col
        shard = warp // warps_per_shard
        head = ctx.inst(W_HEAD)
        slot = self.linear_slot(ctx.inst(W_LAYER))
        cute.arch.mbarrier_wait(ctx.sem(LIN_INPUT), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        raw = ctx.page_tensor(0, BFloat16, cute.make_layout(2 * hk + hv))
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_LIN // 4, cute.make_layout(hv))
        partial = cute.make_tensor(out.iterator + hv, cute.make_layout(shards * width))
        qq, kk = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(hk // 32):
            q = raw[lane + 32 * j].to(Float32)
            k = raw[hk + lane + 32 * j].to(Float32)
            qq = qq + q * q
            kk = kk + k * k
        qscale = cute.math.rsqrt(cute.arch.warp_reduction_sum(qq) + Float32(1e-6)) * cute.math.rsqrt(Float32(hk))
        kscale = cute.math.rsqrt(cute.arch.warp_reduction_sum(kk) + Float32(1e-6))
        decay = cute.math.exp(self.state_decay(ctx, model))
        beta = self.state_beta(ctx, model)
        state = cute.make_rmem_tensor((rows,), Float32)
        dot = Float32(0.0)
        for j in cutlass.range_constexpr(rows):
            row = shard * rows + j
            value = model.rec_state[(slot, head, row, global_col)] * decay
            state[j] = value
            dot = dot + value * (raw[hk + row].to(Float32) * kscale)
        partial[shard * width + col] = dot
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * self.cfg.consumer_warps)
        pred = Float32(0.0)
        for i in cutlass.range_constexpr(shards):
            pred = pred + partial[i * width + col]
        delta = (raw[2 * hk + global_col].to(Float32) - pred) * beta
        dot = Float32(0.0)
        for j in cutlass.range_constexpr(rows):
            row = shard * rows + j
            updated = state[j] + (raw[hk + row].to(Float32) * kscale) * delta
            model.rec_state[(slot, head, row, global_col)] = updated
            dot = dot + updated * (raw[row].to(Float32) * qscale)
        # Every shard has consumed pred before the shared partial is reused.
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * self.cfg.consumer_warps)
        partial[shard * width + col] = dot
        cute.arch.barrier(barrier_id=1, number_of_threads=32 * self.cfg.consumer_warps)
        if shard == 0:
            total = Float32(0.0)
            for i in cutlass.range_constexpr(shards):
                total = total + partial[i * width + col]
            out[col] = _bf(total)
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(LIN_DONE))

    @cute.jit
    def state_decay(self, ctx, model):
        """g = -exp(A_log) * softplus(a + dt_bias) for this head, in fp32."""
        layer, head = ctx.inst(W_LAYER), ctx.inst(W_HEAD)
        slot = self.linear_slot(layer)
        a = model.lin_ba[(1, head)]
        a_log = model.lin_a_log[(slot, head)].to(Float32)
        dt = model.lin_dt_bias[(slot, head)].to(Float32)
        x = a + dt
        # softplus with the reference's own formulation.
        soft = cute.math.log(Float32(1.0) + cute.math.exp(x))
        return -cute.math.exp(a_log) * soft

    @cute.jit
    def state_beta(self, ctx, model):
        """beta = sigmoid(b) for this head, in fp32."""
        head = ctx.inst(W_HEAD)
        b = model.lin_ba[(0, head)]
        return _bf(Float32(1.0) / (Float32(1.0) + cute.math.exp(-b)))

    @cute.jit
    def state_storer(self, ctx, model):
        """Write back this head's state, then its gated-norm output.

        The gated RMSNorm belongs here rather than to OP_LIN_OUT because it is
        per value head (`norm` has head_v_dim entries) and this task already
        owns the head's output columns. Order follows Qwen3_5RMSNormGated:
        normalise in fp32, multiply by the weight in bf16, then by
        silu(z) computed in fp32.
        """
        d = self.dims
        lane = ctx.lane
        layer, head = ctx.inst(W_LAYER), ctx.inst(W_HEAD)
        slot = self.linear_slot(layer)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        for lid in cutlass.range_constexpr(1 + self.state_pages, NUM_PAGES):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(LIN_DONE), 0)
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_LIN // 4,
                               cute.make_layout(2 * hv))
        width = hv // STATE_SHARDS
        first_col = ctx.inst(W_CHUNK) * width
        for i in cutlass.range_constexpr((width + 31) // 32):
            col = lane + 32 * i
            if col < width:
                model.lin_core[head * hv + first_col + col] = out[col].to(BFloat16)
        cute.arch.sync_warp()
        last = Int32(0)
        if lane == 0:
            last = arrive_last(model.bar, ctx.inst(W_SIG_BASE), STATE_SHARDS)
        last = cute.arch.shuffle_sync(last, 0)
        if last == 1:
            # 2. The gated RMSNorm of this head's output columns.
            ss = Float32(0.0)
            for i in cutlass.range_constexpr(hv // 32):
                v = model.lin_core[head * hv + lane + 32 * i].to(Float32)
                ss = ss + v * v
            ss = cute.arch.warp_reduction_sum(ss)
            rstd = cute.math.rsqrt(ss / hv + d.eps)
            for i in cutlass.range_constexpr(hv // 32):
                col = lane + 32 * i
                # Qwen3_5RMSNormGated: the NORMALISED value rounds to bf16, then an
                # BF16 weight product rounds again before FP32 silu(z). This weight is a
                # plain factor, unlike Qwen3_5RMSNorm's (1 + weight) offset.
                normed = _bf(model.lin_core[head * hv + col].to(Float32) * rstd)
                weight = model.lin_norm[(slot, col)].to(Float32)
                z = model.lin_z[head * hv + col].to(Float32)
                gate = z / (Float32(1.0) + cute.math.exp(-z))
                model.lin_core[head * hv + col] = (_bf(weight * normed) * gate).to(BFloat16)
            cute.arch.sync_warp()
            if lane == 0:
                signal_add(model.bar, ctx.inst(W_PUBLISH))
            mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
        page_release(ctx, 0, STORER)
