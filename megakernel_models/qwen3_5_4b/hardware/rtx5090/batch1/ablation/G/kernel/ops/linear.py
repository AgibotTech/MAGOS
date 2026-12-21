"""Width-four causal convolution and gated-delta recurrent updates.

Each state task owns one value-column interval. The final arrival normalizes and gates the complete head. Projection weights retain BF16 checkpoint order.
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
        """This head's fp32 state rows and its scalars; no activation dependency."""
        d = self.dims
        layer, head = ctx.inst(W_LAYER), ctx.inst(W_HEAD)
        slot = self.linear_slot(layer)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        for lid in cutlass.range_constexpr(1, 1 + self.state_pages):
            page_wait(ctx, lid, LAUNCHER)
        fence_proxy_async()
        cute.arch.sync_warp()
        width = hv // STATE_SHARDS
        first_col = ctx.inst(W_CHUNK) * width
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_CONST), hk * width * 4)
        cute.arch.sync_warp()
        # A column shard is one contiguous piece of each original state row.
        per_page = self.cfg.page_bytes // 4
        for group in cutlass.range_constexpr(hk // 32):
            row = group * 32 + ctx.lane
            flat = row * width
            bulk_g2s(ctx.page_ptr(1 + flat // per_page, Float32) + flat % per_page,
                     model.rec_state[(slot, head, row, None)].iterator + first_col,
                     width * 4, ctx.sem(LIN_CONST))

    @cute.jit
    def state_read(self, ctx, flat):
        """One fp32 of the recurrent state, which spans `state_pages` pages.

        The pages are a permutation of physical pages (pid_order), so a flat
        view anchored at page 1 would read whichever physical page happens to
        follow it — and can run past the pool. Every access resolves its own
        logical page instead.
        """
        per_page = self.cfg.page_bytes // 4
        page = ctx.page_tensor(1 + flat // per_page, Float32,
                               cute.make_layout(per_page))
        return page[flat % per_page]

    @cute.jit
    def state_write(self, ctx, flat, value):
        """Inverse of state_read; the storer publishes the page afterwards."""
        per_page = self.cfg.page_bytes // 4
        page = ctx.page_tensor(1 + flat // per_page, Float32,
                               cute.make_layout(per_page))
        page[flat % per_page] = value

    @cute.jit
    def state_consumer(self, ctx, model):
        """Warp w owns value columns [8w, 8w+8) of this head's state.

        Lane l of that warp holds key rows [4l, 4l+4) of those columns: 32 FP32
        recurrent elements per lane, loaded from pages and written back after
        the update. The storer commits these pages to global state.

        Stages (FP32 recurrent state):
          1. S <- S * exp(g)                      lane-local
          2. kv[c] = sum_r S[r, c] * k[r]         warp reduction over lanes
          3. delta[c] = (v[c] - kv[c]) * beta     one lane per column
          4. S[r, c] += k[r] * delta[c]           lane-local after broadcast
          5. out[c] = sum_r S[r, c] * q[r]        warp reduction over lanes
        """
        d = self.dims
        warp, lane = ctx.warp, ctx.lane
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        rows_per_lane = hk // 32
        width = hv // STATE_SHARDS
        cols = width // self.cfg.consumer_warps
        cute.arch.mbarrier_wait(ctx.sem(LIN_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(LIN_CONST), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        if warp == 0:
            mark(ctx, STATE_BEGIN)
        raw = ctx.page_tensor(0, BFloat16, cute.make_layout(2 * hk + hv))
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_LIN // 4,
                               cute.make_layout(2 * hv))

        # q and k are L2-normalised in fp32; q additionally scaled by 1/sqrt(hk).
        qq = Float32(0.0)
        kk = Float32(0.0)
        for j in cutlass.range_constexpr(rows_per_lane):
            qv = raw[lane + 32 * j].to(Float32)
            kv = raw[hk + lane + 32 * j].to(Float32)
            qq = qq + qv * qv
            kk = kk + kv * kv
        qq = cute.arch.warp_reduction_sum(qq)
        kk = cute.arch.warp_reduction_sum(kk)
        q_scale = cute.math.rsqrt(qq + Float32(1e-6)) * cute.math.rsqrt(Float32(hk))
        k_scale = cute.math.rsqrt(kk + Float32(1e-6))

        # This lane's key rows, normalised once.
        qv = cute.make_rmem_tensor((rows_per_lane,), Float32)
        kv = cute.make_rmem_tensor((rows_per_lane,), Float32)
        for j in cutlass.range_constexpr(rows_per_lane):
            qv[j] = raw[lane * rows_per_lane + j].to(Float32) * q_scale
            kv[j] = raw[hk + lane * rows_per_lane + j].to(Float32) * k_scale

        decay = cute.math.exp(self.state_decay(ctx, model))
        beta = self.state_beta(ctx, model)

        # Stage 1: load and decay this lane's block of the state.
        reg = cute.make_rmem_tensor((rows_per_lane * cols,), Float32)
        for c in cutlass.range_constexpr(cols):
            for j in cutlass.range_constexpr(rows_per_lane):
                row = lane * rows_per_lane + j
                reg[c * rows_per_lane + j] = \
                    self.state_read(ctx, row * width + warp * cols + c) * decay

        # Stage 2/3: kv[c] = sum_r S[r,c] k[r]; delta[c] = (v[c] - kv[c]) beta.
        delta = cute.make_rmem_tensor((cols,), Float32)
        for c in cutlass.range_constexpr(cols):
            acc = Float32(0.0)
            for j in cutlass.range_constexpr(rows_per_lane):
                acc = acc + reg[c * rows_per_lane + j] * kv[j]
            acc = cute.arch.warp_reduction_sum(acc)
            v_c = raw[2 * hk + ctx.inst(W_CHUNK) * width + warp * cols + c].to(Float32)
            delta[c] = (v_c - acc) * beta

        # Stage 4/5: rank-1 update, then out[c] = sum_r S[r,c] q[r].
        for c in cutlass.range_constexpr(cols):
            acc = Float32(0.0)
            for j in cutlass.range_constexpr(rows_per_lane):
                value = reg[c * rows_per_lane + j] + kv[j] * delta[c]
                reg[c * rows_per_lane + j] = value
                acc = acc + value * qv[j]
            acc = cute.arch.warp_reduction_sum(acc)
            if lane == 0:
                # HF recurrent output returns to the query's BF16 dtype
                # before the gated RMSNorm; recurrent state stays FP32.
                out[warp * cols + c] = _bf(acc)

        # Write the updated block back to the pages; the storer publishes them.
        for c in cutlass.range_constexpr(cols):
            for j in cutlass.range_constexpr(rows_per_lane):
                row = lane * rows_per_lane + j
                self.state_write(ctx, row * width + warp * cols + c,
                                 reg[c * rows_per_lane + j])
        cute.arch.sync_warp()
        if warp == 0:
            mark(ctx, STATE_END)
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
        # 1. The updated state, straight out of the page the consumer wrote.
        width = hv // STATE_SHARDS
        first_col = ctx.inst(W_CHUNK) * width
        per_page = self.cfg.page_bytes // 4
        for i in cutlass.range_constexpr((hk * width + 31) // 32):
            flat = lane + 32 * i
            if flat < hk * width:
                page = ctx.page_tensor(1 + flat // per_page, Float32,
                                       cute.make_layout(per_page))
                model.rec_state[(slot, head, flat // width, first_col + flat % width)] = page[flat % per_page]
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
        for lid in cutlass.range_constexpr(0, 1 + self.state_pages):
            page_release(ctx, lid, STORER)
