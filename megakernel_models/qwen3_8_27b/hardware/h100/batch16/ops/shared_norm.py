"""Normalize one request using the 512-thread reduction tree of the reference."""

from ...primitives import add_rn, mul_rn, weight_ptr
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32
from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.sync import wait_header, signal_tile
from ..instructions import W_CHUNK, W_LAYER, W_START
from .events import (
    CONSUMER_MATH_END_BASE,
    CONSUMER_READY_BASE,
    LAUNCHER,
    LOADER_COPY_BEGIN,
    MV_INPUT,
    MV_CONST,
    MV_DONE,
    NUM_PAGES,
    RMS_BEGIN,
    RMS_END,
    SIGNAL,
    STORER,
    STORE_BEGIN,
    STORE_END,
    mark,
    page_release,
    page_wait,
)

ROW, VEC, ROW_BYTES, NORM_PAGE = 5120, 8, 10240, 8


class SharedNormRoles:
    @cute.jit
    def norm_init(self, ctx):
        cute.arch.mbarrier_init(ctx.sem(MV_INPUT), 1)
        cute.arch.mbarrier_init(ctx.sem(MV_CONST), 1)
        cute.arch.mbarrier_init(ctx.sem(MV_DONE), 16)
        return Int32(3)

    @cute.jit
    def norm_dependent_loader(self, ctx, model):
        wait_header(ctx, model.bar)
        fence_proxy_async()
        mark(ctx, LOADER_COPY_BEGIN)
        if ctx.lane == 0:
            # The consumer reads the rows straight from GMEM, so the staging pages stay free
            # for the next instruction weight stream.
            fence_dependency_global()
            cute.arch.mbarrier_arrive(ctx.sem(MV_INPUT))

    @cute.jit
    def norm_nondependent_loader(self, ctx, model):
        page_wait(ctx, NORM_PAGE, LAUNCHER)
        fence_proxy_async()
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_CONST), ROW_BYTES)
            if ctx.inst(W_CHUNK) == 2:
                bulk_g2s(
                    ctx.page_ptr(NORM_PAGE, BFloat16),
                    model.ln_final.iterator,
                    ROW_BYTES,
                    ctx.sem(MV_CONST),
                )
            elif ctx.inst(W_CHUNK) == 1:
                bulk_g2s(
                    ctx.page_ptr(NORM_PAGE, BFloat16),
                    weight_ptr(model, ctx.inst(W_LAYER), weight_slots.MLP_NORM),
                    ROW_BYTES,
                    ctx.sem(MV_CONST),
                )
            else:
                bulk_g2s(
                    ctx.page_ptr(NORM_PAGE, BFloat16),
                    weight_ptr(model, ctx.inst(W_LAYER), weight_slots.ATTN_NORM),
                    ROW_BYTES,
                    ctx.sem(MV_CONST),
                )

    @cute.jit
    def norm_consumer(self, ctx, model):
        warp, lane = ctx.warp, ctx.lane
        cute.arch.mbarrier_wait(ctx.sem(MV_INPUT), 0)
        mark(ctx, CONSUMER_READY_BASE + warp)
        request = ctx.inst(W_START)
        cute.arch.mbarrier_wait(ctx.sem(MV_CONST), 0)
        mark(ctx, RMS_BEGIN)
        sums = [Float32(0), Float32(0), Float32(0), Float32(0)]
        src = model.hidden[(request, None)].iterator
        for j in cutlass.range_constexpr(3):
            offset = (warp * 32 + lane + j * 512) * 4
            if offset < ROW:
                vector = cute.make_tensor(src + offset, cute.make_layout(4))
                values = cute.make_fragment_like(vector)
                cute.autovec_copy(vector, values)
                for sub in cutlass.range_constexpr(4):
                    x = values[sub].to(Float32)
                    sums[sub] = add_rn(sums[sub], mul_rn(x, x))
        # Keep the reference's vector-of-four accumulation and half-tree order.
        partial = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(512))
        partial[warp * 32 + lane] = add_rn(
            add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]
        )
        cute.arch.barrier(barrier_id=1, number_of_threads=512)
        if warp == 0:
            tree = []
            for index in cutlass.range_constexpr(16):
                tree.append(partial[index * 32 + lane])
            for level in cutlass.range_constexpr(4):
                jump = 8 >> level
                for i in cutlass.range_constexpr(jump):
                    tree[i] = add_rn(tree[i], tree[i + jump])
            ss = tree[0]
            for i in cutlass.range_constexpr(5):
                ss = add_rn(ss, cute.arch.shuffle_sync_down(ss, offset=1 << i))
            if lane == 0:
                partial[0] = cute.math.rsqrt(
                    add_rn(mul_rn(ss, Float32(1 / ROW)), Float32(self.dims.eps))
                )
        cute.arch.barrier(barrier_id=1, number_of_threads=512)
        rstd = partial[0]
        w = cute.zipped_divide(
            ctx.page_tensor(NORM_PAGE, BFloat16, cute.make_layout(ROW)), (VEC,)
        )
        x = cute.zipped_divide(model.hidden[(request, None)], (VEC,))
        for j in cutlass.range_constexpr(2):
            v = lane + 32 * warp + 512 * j
            if v < ROW // VEC:
                xf = cute.make_fragment_like(x[(None, v)])
                wf = cute.make_fragment_like(w[(None, v)])
                cute.autovec_copy(x[(None, v)], xf)
                cute.autovec_copy(w[(None, v)], wf)
                for k in cutlass.range_constexpr(VEC):
                    xf[k] = mul_rn(
                        mul_rn(xf[k].to(Float32), rstd),
                        add_rn(Float32(1), wf[k].to(Float32)),
                    ).to(BFloat16)
                cute.autovec_copy(xf, model.normalized[(v, request, None)])
        mark(ctx, RMS_END)
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            ctx.finish_page(NORM_PAGE, 1)
            cute.arch.mbarrier_arrive(ctx.sem(MV_DONE))

    @cute.jit
    def norm_storer(self, ctx, model):
        for lid in cutlass.range_constexpr(NUM_PAGES):
            if cutlass.const_expr(lid != NORM_PAGE):
                page_wait(ctx, lid, STORER)
                page_release(ctx, lid, STORER)
        cute.arch.mbarrier_wait(ctx.sem(MV_DONE), 0)
        mark(ctx, STORE_BEGIN)
        if ctx.lane == 0:
            signal_tile(ctx, model.bar, 0)
        mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
