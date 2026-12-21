"""Qwen3.8-27B batch 4 linear-attention roles with observed Torch arithmetic.

Conv computes four products in FP32, rounds to BF16, then applies SiLU.
The recurrent task maps each warp to8 columns, with4 interleaved row groups
and4 independent accumulators per group, matching Torch's32x4 output-vector4
reduction. Separate RN products/additions preserve tensor-op boundaries;
query scaling uses Torch's rounded reciprocal of the Python sqrt scalar.
The storer applies the per-head gated RMSNorm with ascending32-lane reduction
and explicit BF16 boundaries. Scalar A/B projections are acquired from their
producer counter, not recomputed from input here.
"""
from ...primitives import add_rn, mul_rn, round_bf, round_bf16, weight_ptr
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from Megatemplate.copy import (bulk_g2s, bulk_s2g, bulk_commit, wait_store,
                               fence_proxy_async, fence_dependency_global)
from Megatemplate.sync import signal_tile, wait_header, arrive_last
from ..instructions import (
    CONV_ROWS, W_HEAD, W_LAYER, W_START, W_REQUEST, W_CONV_REDUCE, STATE_FIRST, STATE_PITCH, STATE_ROWS_PER_PAGE)
from .events import (
    LIN_INPUT, LIN_CONST, LIN_DONE, LIN_SEMAPHORES, SCRATCH_LIN,
    LIN_STATE0, LIN_STATE1, LIN_STATE2, LIN_STATE3,
    LIN_PAGE0, LIN_PAGE1, LIN_PAGE2, LIN_PAGE3,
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
        for s in (LIN_STATE0, LIN_STATE1, LIN_STATE2, LIN_STATE3):
            cute.arch.mbarrier_init(ctx.sem(s), 1)
        for s in (LIN_PAGE0, LIN_PAGE1, LIN_PAGE2, LIN_PAGE3):
            cute.arch.mbarrier_init(ctx.sem(s), 4)
        return Int32(LIN_SEMAPHORES)

    # ---- conv ---------------------------------------------------------- #
    @cute.jit
    def conv_dependent_loader(self, ctx, model):
        """This token's [q;k;v] channels, after the input projections published."""
        block, request = ctx.inst(W_START), ctx.inst(W_REQUEST)
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, LOADER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            fence_dependency_global()
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_INPUT), CONV_ROWS * 2)
            bulk_g2s(ctx.page_ptr(0, BFloat16),
                     model.lin_qkv[(request, None)].iterator + block * CONV_ROWS,
                     CONV_ROWS * 2, ctx.sem(LIN_INPUT))

    @cute.jit
    def conv_nondependent_loader(self, ctx, model):
        """The conv taps and this layer's conv window: no activation dependency."""
        d = self.dims
        layer, block, request = ctx.inst(W_LAYER), ctx.inst(W_START), ctx.inst(W_REQUEST)
        slot = self.linear_slot(layer)
        # Logical pages are scoped to this instruction: raw0, taps/window1.
        # Request-private GMEM offsets remain explicit; page ownership is phased.
        page = Int32(1)
        page_wait(ctx, page, LAUNCHER)
        fence_proxy_async()
        cute.arch.sync_warp()
        if ctx.lane == 0:
            taps = CONV_ROWS * d.conv_kernel * 2
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_CONST), 2 * taps)
            bulk_g2s(ctx.page_ptr(page, BFloat16),
                     weight_ptr(model, layer, weight_slots.CONV) + block * CONV_ROWS * self.dims.conv_kernel,
                     taps, ctx.sem(LIN_CONST))
            bulk_g2s(ctx.page_ptr(page, BFloat16) + CONV_ROWS * d.conv_kernel,
                     model.conv_state[(request, slot, block * CONV_ROWS, None)].iterator,
                     taps, ctx.sem(LIN_CONST))

    @cute.jit
    def conv_consumer(self, ctx, model):
        """Lane-parallel over channels: shift the window, reduce in bf16, SiLU."""
        d = self.dims
        warp, lane = ctx.warp, ctx.lane
        request, page = ctx.inst(W_REQUEST), Int32(1)
        cute.arch.mbarrier_wait(ctx.sem(LIN_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(LIN_CONST), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        if warp == 0:
            mark(ctx, CONV_BEGIN)
        token = ctx.page_tensor(0, BFloat16, cute.make_layout(CONV_ROWS))
        const = ctx.page_tensor(page, BFloat16, cute.make_layout(2 * CONV_ROWS * d.conv_kernel))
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
                # F.conv1d sums the taps in fp32 and rounds once;
                # bf16 x bf16 products are exact in fp32, so only the sum rounds.
                acc = Float32(0.0)
                for t in cutlass.range_constexpr(d.conv_kernel):
                    acc = acc + (scratch[channel * d.conv_kernel + t].to(Float32)
                                 * const[channel * d.conv_kernel + t].to(Float32))
                x = round_bf16(acc)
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
        """Publish this request's activated channels and its advanced window."""
        d = self.dims
        lane, layer, block = ctx.lane, ctx.inst(W_LAYER), ctx.inst(W_START)
        request, page = ctx.inst(W_REQUEST), Int32(1)
        slot = self.linear_slot(layer)
        # The two pages this task owns are released at the end; every other one
        # is returned now so the next instruction can map onto it.
        for lid in cutlass.range_constexpr(NUM_PAGES):
            if lid != 0 and lid != page:
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(LIN_DONE), 0)
        mark(ctx, STORE_BEGIN)
        scratch = cute.make_tensor(ctx.scratch_ptr(BFloat16) + SCRATCH_LIN // 2,
                                   cute.make_layout(2 * CONV_ROWS * d.conv_kernel))
        for i in cutlass.range_constexpr(CONV_ROWS // 32):
            channel = lane + 32 * i
            model.lin_conv_out[(request, block * CONV_ROWS + channel)] = \
                scratch[CONV_ROWS * d.conv_kernel + channel]
            for t in cutlass.range_constexpr(d.conv_kernel):
                model.conv_state[(request, slot, block * CONV_ROWS + channel, t)] = \
                    scratch[channel * d.conv_kernel + t]
        cute.arch.sync_warp()
        if lane == 0:
            signal_tile(ctx, model.bar, block)
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
        page_release(ctx, 0, STORER)
        page_release(ctx, page, STORER)

    # ---- delta-rule state ----------------------------------------------- #
    @cute.jit
    def state_dependent_loader(self, ctx, model):
        """This head's q/k/v slices of the conv output, and the input vector.

        q and k belong to key head `head // linear_gqa`; v is this head's own.
        """
        d = self.dims
        head, request = ctx.inst(W_HEAD), ctx.inst(W_REQUEST)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, LOADER)
        fence_proxy_async()
        cute.arch.sync_warp()
        fence_dependency_global()
        key_head = head // d.linear_gqa
        base = model.lin_qkv[(request, None)].iterator
        raw = ctx.page_ptr(0, BFloat16)
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                ctx.sem(LIN_INPUT), (2 * hk + 2 * hv) * 2
            )
        cute.arch.sync_warp()
        if ctx.lane < 3:
            source = key_head * hk + ctx.lane * d.linear_key_dim
            if ctx.lane == 2:
                source = 2 * d.linear_key_dim + head * hv
            bulk_g2s(raw + ctx.lane * hk, base + source, hk * 2, ctx.sem(LIN_INPUT))
        elif ctx.lane == 3:
            gate_offset = (2 * hk + hv) * (1 + 2 * d.conv_kernel)
            bulk_g2s(
                raw + gate_offset,
                model.lin_z[(request, None)].iterator + head * hv,
                hv * 2,
                ctx.sem(LIN_INPUT),
            )

    @cute.jit
    def state_nondependent_loader(self, ctx, model):
        """This head's fp32 state rows and its scalars; no activation dependency."""
        d = self.dims
        layer, head, request = ctx.inst(W_LAYER), ctx.inst(W_HEAD), ctx.inst(W_REQUEST)
        slot = self.linear_slot(layer)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        page_wait(ctx, 0, LAUNCHER)
        for lid in cutlass.range_constexpr(STATE_FIRST, STATE_FIRST + self.state_pages):
            page_wait(ctx, lid, LAUNCHER)
        fence_proxy_async()
        cute.arch.sync_warp()
        channels = 2 * hk + hv
        taps_bytes = channels * d.conv_kernel * 2
        raw = ctx.page_ptr(0, BFloat16)
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(
                ctx.sem(LIN_CONST), 2 * taps_bytes + hv * 2
            )
        cute.arch.sync_warp()
        if ctx.lane < 6:
            part = ctx.lane % 3
            key_head = head // d.linear_gqa
            first = part * d.linear_key_dim + key_head * hk
            if part == 2:
                first = 2 * d.linear_key_dim + head * hv
            offset = channels + part * hk * d.conv_kernel
            if ctx.lane < 3:
                bulk_g2s(
                    raw + offset,
                    weight_ptr(model, layer, weight_slots.CONV) + first * d.conv_kernel,
                    hk * d.conv_kernel * 2,
                    ctx.sem(LIN_CONST),
                )
            else:
                bulk_g2s(
                    raw + offset + channels * d.conv_kernel,
                    model.conv_state[(request, slot, first, None)].iterator,
                    hk * d.conv_kernel * 2,
                    ctx.sem(LIN_CONST),
                )
        elif ctx.lane == 6:
            gate_offset = channels * (1 + 2 * d.conv_kernel)
            bulk_g2s(
                raw + gate_offset + hv,
                weight_ptr(model, layer, weight_slots.LIN_NORM),
                hv * 2,
                ctx.sem(LIN_CONST),
            )
        elif ctx.lane < 7 + self.state_pages:
            page = ctx.lane - 7
            count = STATE_ROWS_PER_PAGE * STATE_PITCH * 4
            src = model.rec_state[(request, slot, head, 0, None)].iterator
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(LIN_STATE0 + page), count)
            bulk_g2s(
                ctx.page_ptr(STATE_FIRST + page, Float32),
                src + page * (count // 4),
                count,
                ctx.sem(LIN_STATE0 + page),
            )

    @cute.jit
    def state_read(self, ctx, flat):
        """One fp32 of the recurrent state, which spans `state_pages` pages.

        The pages are a permutation of physical pages (pid_order), so a flat
        view anchored at page 1 would read whichever physical page happens to
        follow it — and can run past the pool. Every access resolves its own
        logical page instead.
        """
        per_page = STATE_ROWS_PER_PAGE * STATE_PITCH * 4 // 4
        page = ctx.page_tensor(STATE_FIRST + flat // per_page, Float32,
                               cute.make_layout(per_page))
        return page[flat % per_page]

    @cute.jit
    def state_write(self, ctx, flat, value):
        """Inverse of state_read; the storer publishes the page afterwards."""
        per_page = STATE_ROWS_PER_PAGE * STATE_PITCH * 4 // 4
        page = ctx.page_tensor(STATE_FIRST + flat // per_page, Float32,
                               cute.make_layout(per_page))
        page[flat % per_page] = value

    @cute.jit
    def state_consumer(self, ctx, model):
        """Exact observed Torch output-vector4 sum:4 row groups,4 accumulators.

        Warp w owns8 value columns. Lane y*8+x owns column8*w+x and
        rows y+4*j (j0..31), holding32 state values. This reproduces Torch's
        block32x4 reduction arithmetic while using all16 consumer warps.
        Explicit RN multiply/add preserves its separate tensor operations.
        """
        d=self.dims;warp,lane=ctx.warp,ctx.lane
        request=ctx.inst(W_REQUEST);hk,hv=d.linear_key_head_dim,d.linear_value_head_dim
        cute.arch.mbarrier_wait(ctx.sem(LIN_INPUT),0)
        cute.arch.mbarrier_wait(ctx.sem(LIN_CONST),0)
        mark(ctx,CONSUMER_READY_BASE+warp)
        if warp==0:mark(ctx,STATE_BEGIN)
        channels=2*hk+hv
        raw=ctx.page_tensor(0,BFloat16,cute.make_layout(channels*(1+2*d.conv_kernel)))
        channel=warp*32+lane
        if channel<channels:
            next_value=raw[channel]
            conv=Float32(0)
            window=channels+channels*d.conv_kernel+channel*d.conv_kernel
            for tap in cutlass.range_constexpr(d.conv_kernel):
                value=next_value
                if cutlass.const_expr(tap+1<d.conv_kernel):value=raw[window+tap+1]
                conv=conv+value.to(Float32)*raw[channels+channel*d.conv_kernel+tap].to(Float32)
                # Ascending shift: each element is read before it is overwritten.
                raw[window+tap]=value
                if channel>=2*hk:
                    model.conv_state[(request,self.linear_slot(ctx.inst(W_LAYER)),
                        2*d.linear_key_dim+ctx.inst(W_HEAD)*hv+channel-2*hk,tap)]=value
            x=round_bf16(conv)
            raw[channel]=(x/(Float32(1)+cute.math.exp(-x))).to(BFloat16)
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_LIN//4,cute.make_layout(2*hv))
        qq,kk=Float32(0),Float32(0)
        for j in cutlass.range_constexpr(4):
            q=raw[lane+32*j].to(Float32);k=raw[hk+lane+32*j].to(Float32)
            qq=add_rn(qq,mul_rn(q,q));kk=add_rn(kk,mul_rn(k,k))
        for i in cutlass.range_constexpr(5):
            qq=add_rn(qq,cute.arch.shuffle_sync_down(qq,offset=1<<i))
            kk=add_rn(kk,cute.arch.shuffle_sync_down(kk,offset=1<<i))
        qq=cute.arch.shuffle_sync(qq,0);kk=cute.arch.shuffle_sync(kk,0)
        qi=cute.math.rsqrt(add_rn(qq,Float32(1e-6)))
        ki=cute.math.rsqrt(add_rn(kk,Float32(1e-6)))
        decay=cute.math.exp(self.state_decay(ctx,model));beta=self.state_beta(ctx,model)
        y,col=lane//8,warp*8+lane%8
        # The state is stored transposed, so this warp's eight value columns live
        # in one page (32 value columns) and every one of its 32 key entries is in
        # that page: the page can be loaded, computed and retired on its own.
        state_page_id=warp//4
        cute.arch.mbarrier_wait(ctx.sem(LIN_STATE0+state_page_id),0)
        state_page=ctx.page_tensor(STATE_FIRST+state_page_id,Float32,cute.make_layout(STATE_ROWS_PER_PAGE * STATE_PITCH))
        reg=cute.make_rmem_tensor((32,),Float32)
        sums=[Float32(0),Float32(0),Float32(0),Float32(0)]
        row_base = (warp % 4) * 1024 + lane * 4
        for part in cutlass.range_constexpr(8):
            group = cute.make_tensor(state_page.iterator + row_base + part * 128, cute.make_layout(4))
            state = cute.make_fragment_like(group)
            cute.autovec_copy(group, state)
            for element in cutlass.range_constexpr(4):
                j = part * 4 + element
                row = y + 4 * j
                reg[j] = mul_rn(state[element], decay)
                k = mul_rn(raw[hk+row].to(Float32),ki)
                sums[element] = add_rn(sums[element], mul_rn(reg[j], k))
        acc=add_rn(add_rn(add_rn(sums[0],sums[1]),sums[2]),sums[3])
        acc=add_rn(acc,cute.arch.shuffle_sync_down(acc,offset=16))
        acc=add_rn(acc,cute.arch.shuffle_sync_down(acc,offset=8))
        acc=cute.arch.shuffle_sync(acc,lane%8)
        delta=mul_rn(add_rn(raw[2*hk+col].to(Float32),-acc),beta)
        sums2=[Float32(0),Float32(0),Float32(0),Float32(0)]
        for part in cutlass.range_constexpr(8):
            group = cute.make_tensor(state_page.iterator + row_base + part * 128, cute.make_layout(4))
            state = cute.make_fragment_like(group)
            for element in cutlass.range_constexpr(4):
                j = part * 4 + element
                row = y + 4 * j
                k = mul_rn(raw[hk+row].to(Float32),ki)
                q = mul_rn(mul_rn(raw[row].to(Float32),qi),Float32(hk**-.5))
                value = add_rn(reg[j],mul_rn(k,delta))
                state[element] = value
                sums2[element] = add_rn(sums2[element],mul_rn(value,q))
            cute.autovec_copy(state, group)
        acc2=add_rn(add_rn(add_rn(sums2[0],sums2[1]),sums2[2]),sums2[3])
        acc2=add_rn(acc2,cute.arch.shuffle_sync_down(acc2,offset=16))
        acc2=add_rn(acc2,cute.arch.shuffle_sync_down(acc2,offset=8))
        if y==0:out[col]=acc2
        cute.arch.sync_warp()
        if warp==0:mark(ctx,STATE_END)
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(LIN_PAGE0+state_page_id))
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(LIN_DONE))

    @cute.jit
    def state_decay(self, ctx, model):
        """g = -exp(A_log) * softplus(a + dt_bias) for this head, in fp32."""
        layer, head = ctx.inst(W_LAYER), ctx.inst(W_HEAD)
        slot = self.linear_slot(layer)
        a = model.lin_ba[(ctx.inst(W_REQUEST), 1, head)]
        a_log = cute.make_tensor(weight_ptr(model, layer, weight_slots.A_LOG), cute.make_layout(self.dims.linear_value_heads))[head].to(Float32)
        dt = cute.make_tensor(weight_ptr(model, layer, weight_slots.DT_BIAS), cute.make_layout(self.dims.linear_value_heads))[head].to(Float32)
        x = a + dt                     # `a` is already the bf16 projection value
        # torch.nn.functional.softplus: log1p(exp(x)), and x itself above 20.
        soft = cute.math.log1p(cute.math.exp(x))
        if x > Float32(20.0):
            soft = x
        return -cute.math.exp(a_log) * soft

    @cute.jit
    def state_beta(self, ctx, model):
        """beta = sigmoid(b) as the reference evaluates it: on the bf16 tensor,
        so the result is rounded to bf16 (b itself is already bf16-valued)."""
        head = ctx.inst(W_HEAD)
        b = model.lin_ba[(ctx.inst(W_REQUEST), 0, head)]
        return round_bf(Float32(1.0) / (Float32(1.0) + cute.math.exp(-b)))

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
        request = ctx.inst(W_REQUEST)
        slot = self.linear_slot(layer)
        hk, hv = d.linear_key_head_dim, d.linear_value_head_dim
        # Everything outside this task's own pages [0, STATE_FIRST..) is
        # returned now; its own pages go back after the state write-back.
        for lid in cutlass.range_constexpr(NUM_PAGES):
            if lid != 0 and not (STATE_FIRST <= lid < STATE_FIRST + self.state_pages):
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_LIN // 4,
                               cute.make_layout(2 * hv))
        # 1. The updated state goes back as one TMA bulk store per page, issued
        #    now so it overlaps the gated norm below. The consumer wrote the
        #    pages with generic stores, so the async proxy is fenced first.
        per_page = STATE_ROWS_PER_PAGE * STATE_PITCH * 4
        dst = model.rec_state[(request, slot, head, 0, None)].iterator
        if lane<self.state_pages:
            cute.arch.mbarrier_wait(ctx.sem(LIN_PAGE0+lane),0)
            fence_proxy_async()
            bulk_s2g(dst+lane*(per_page//4),ctx.page_ptr(STATE_FIRST+lane,Float32),per_page)
            bulk_commit()
        cute.arch.mbarrier_wait(ctx.sem(LIN_DONE), 0)
        if lane == 0:

            last=arrive_last(model.bar,ctx.inst(W_CONV_REDUCE),d.linear_gqa)
            if last==1:
                # Every sibling has finished reading its staged original window.
                # Its LIN_DONE->storer->acq_rel arrival orders those reads before
                # this unique update. No sibling waits on a not-yet-scheduled task.
                channels=2*hk+hv
                window=ctx.page_ptr(0,BFloat16)+channels*(1+d.conv_kernel)
                key_head=head//d.linear_gqa
                bulk_s2g(model.conv_state[(request,slot,key_head*hk,None)].iterator,
                         window,hk*d.conv_kernel*2)
                bulk_s2g(model.conv_state[(request,slot,d.linear_key_dim+key_head*hk,None)].iterator,
                         window+hk*d.conv_kernel,hk*d.conv_kernel*2)
                bulk_commit()
        # 2. The gated RMSNorm of this head's output columns.
        gate_offset=(2*hk+hv)*(1+2*d.conv_kernel)
        gated=ctx.page_tensor(0,BFloat16,cute.make_layout(gate_offset+2*hv))
        ss = Float32(0.0)
        for i in cutlass.range_constexpr(hv // 32):
            v = round_bf(out[lane + 32 * i])      # the reference norms the bf16 core
            ss = add_rn(ss,mul_rn(v,v))
        for i in cutlass.range_constexpr(5):
            ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
        ss=cute.arch.shuffle_sync(ss,0)
        rstd=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/hv)),Float32(d.eps)))
        for i in cutlass.range_constexpr(hv // 32):
            col = lane + 32 * i
            # Qwen3_5RMSNormGated on the bf16 checkpoint: the normalised value
            # rounds to bf16 and so does its product with the bf16 weight; silu(z)
            # is fp32 and the final product rounds once. The weight
            # is a plain factor, unlike Qwen3_5RMSNorm's (1 + weight) offset.
            normed=round_bf(mul_rn(round_bf(out[col]),rstd))
            weight = gated[gate_offset+hv+col].to(Float32)
            z = gated[gate_offset+col].to(Float32)
            gate = z / (Float32(1.0) + cute.math.exp(-z))
            # bf16 weight x bf16 value is a bf16 product (rounded); silu(z) is
            # fp32 and the final product rounds once.
            model.lin_core[((head*hv+col)//8,request,col%8)] = round_bf(mul_rn(round_bf(mul_rn(weight,normed)),gate)).to(BFloat16)
        cute.arch.sync_warp()
        # LinearOut consumes lin_core as soon as this head is published. The
        # same layer revisits its private state on the next kernel launch.
        # Each DMA issuer drains its own group before returning shared pages.
        if lane==0:signal_tile(ctx,model.bar,head)
        if lane<self.state_pages:wait_store()
        cute.arch.sync_warp()
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
        page_release(ctx, 0, STORER)
        for lid in cutlass.range_constexpr(STATE_FIRST, STATE_FIRST + self.state_pages):
            page_release(ctx, lid, STORER)
