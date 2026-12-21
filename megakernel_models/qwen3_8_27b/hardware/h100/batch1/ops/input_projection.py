"""H100 batch-one weight lookahead for UpGate and the linear Q/K/V/Z projections."""

from ...primitives import load_a, mma_16816, weight_ptr
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint32

from Megatemplate import timing as tm
from Megatemplate.copy import bulk_g2s, fence_proxy_async
from ... import weights as weight_slots
from .. import page_layout as pg
from ..instructions import (
    NORM_CACHE_PAGE,
    OP_LIN_IN,
    OP_QKV,
    OP_LMHEAD,
    OP_UPGATE,
    OUT_ROWS,
    W_CHUNK,
    W_LAYER,
    W_REUSE_NORM,
    W_START,
)
from .events import (
    CONSUMER_MATH_END_BASE,
    CONSUMER_READY_BASE,
    IMMUTABLE_BEGIN,
    IMMUTABLE_END,
    LAUNCHER,
    NUM_PAGES,
    PAGE_BASE,
    PID_BASE,
    QKV_CONV_SEM,
    SCRATCH_LIN,
    kv_mark,
    mark,
)
from .matvec import S_DONE, S_XFULL
from .tiled_raw_loader import S_FREE, S_WFULL


class InputProjectionRoles:
    @cute.jit
    def linear_input_weight_loader(self, ctx, model):
        if ctx.opcode == OP_LIN_IN and ctx.inst(W_CHUNK) == 0 and ctx.lane == 0:
            layer = ctx.inst(W_LAYER)
            row = ctx.inst(W_START) * OUT_ROWS[OP_LIN_IN]
            taps = OUT_ROWS[OP_LIN_IN] * self.dims.conv_kernel
            scratch = ctx.scratch_ptr(BFloat16) + SCRATCH_LIN // 2
            fence_proxy_async()
            sem = ctx.sem(QKV_CONV_SEM)
            cute.arch.mbarrier_arrive_and_expect_tx(sem, 4 * taps)
            bulk_g2s(
                scratch,
                weight_ptr(model, layer, weight_slots.CONV) + row * self.dims.conv_kernel,
                2 * taps,
                sem,
            )
            window = model.conv_state[(0, self.linear_slot(layer), row, None)].iterator
            bulk_g2s(scratch + taps, window, 2 * taps, sem)
        self.projection_window_loader(ctx, model)

    @cute.jit
    def projection_window_loader(self, ctx, model):
        lane = ctx.lane
        block = ctx.inst(W_START)
        # Device address matches LinearInputWeights.indices for Q, K, V and Z.
        logical = (block // 4) * 32 + block % 4
        if ctx.inst(W_CHUNK) == 1:
            logical = (block // 12) * 32 + 9 + 2 * (block % 12)
        elif block >= 128:
            value_tile = block - 128
            logical = (value_tile // 12) * 32 + 8 + 2 * (value_tile % 12)
        elif block >= 64:
            k = block - 64
            logical = (k // 4) * 32 + 4 + k % 4
        part = lane % 2
        size = 32768
        layer = ctx.inst(W_LAYER)
        if ctx.opcode == OP_LMHEAD:
            layer = Int32(0)
        address = (weight_ptr(model,layer,weight_slots.LIN_QKV) +
                   ((logical // 32) * 5 * 32 + logical % 32) * 32768 + part * (size // 2)).toint()
        pitch = Int32(32 * 32768)
        if ctx.opcode == OP_UPGATE:
            slot = Int32(weight_slots.GATE)
            if part:
                slot = Int32(weight_slots.UP)
            address = (weight_ptr(model,ctx.inst(W_LAYER),slot) + block * 16384).toint()
            pitch = Int32(self.dims.inter * 1024)
        elif ctx.opcode == OP_LMHEAD:
            group = block // 16
            members = cute.math.min(Int32(16), self.dims.vocab//32 - group*16)
            pitch = members*32768
            address = (model.w_lm.iterator+(group*16*5+block%16)*32768+part*16384).toint()
        elif ctx.opcode == OP_QKV:
            group = block // 16
            members = cute.math.min(Int32(16), self.dims.q_gate_dim//32-group*16)
            pitch = members*32768
            address = (weight_ptr(model,layer,weight_slots.Q)+(group*16*5+block%16)*32768+part*16384).toint()
        src = cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)
        mark(ctx, IMMUTABLE_BEGIN)
        for chunk in range(5):
            bank = chunk % 2
            kv_mark(ctx, chunk, 0)
            if chunk < 2:
                if lane < 7:
                    lid = bank * pg.FULL_PAGES + lane
                    if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
                        ctx.record(PAGE_BASE + (LAUNCHER * NUM_PAGES + lid) * 4)
                    ctx.wait_page(lid)
                    if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
                        ctx.record(PAGE_BASE + (LAUNCHER * NUM_PAGES + lid) * 4 + 1)
                        ctx.record_value(PID_BASE + lid,ctx.pid(lid))
            else:
                cute.arch.mbarrier_wait(ctx.sem(S_FREE + bank), (chunk // 2 - 1) & 1)
            cute.arch.sync_warp()
            kv_mark(ctx, chunk, 1)
            sem = ctx.sem(S_WFULL + bank)
            fence_proxy_async()
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(sem, 65536)
            cute.arch.sync_warp()
            kv_mark(ctx, chunk, 2)
            if lane < 2:
                dst = ctx.page_ptr(7 * bank, BFloat16) + part * (size // 2)
                bulk_g2s(dst, src + chunk * pitch, size, sem)
            kv_mark(ctx, chunk, 3)
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def is_input_projection(self, ctx):
        return ctx.opcode == OP_LMHEAD or (ctx.opcode == OP_QKV and ctx.inst(W_START)*32 < self.dims.q_gate_dim) or ctx.opcode == OP_UPGATE or (ctx.opcode == OP_LIN_IN and ctx.inst(W_CHUNK) < 2)

    @cute.jit
    def input_projection_consumer(self, ctx, model):
        lane, warp = ctx.lane, ctx.warp
        half, k_partition = warp // 8, warp % 8
        row = lane % 16
        input_ptr = ctx.page_ptr(NORM_CACHE_PAGE, BFloat16) + (lane % 4) * 2 + k_partition * 16
        stride = Int32(512)
        page_id = half * 4 + row // 4
        atom = (2 * k_partition + lane // 16 + row) % 8
        start = (k_partition // 4) * 256 + (row % 4) * 64 + atom * 8
        first_bank = ctx.page_ptr(0, BFloat16) + page_id * 4096 + start
        second_bank = ctx.page_ptr(7, BFloat16) + page_id * 4096 + start
        if ctx.opcode == OP_UPGATE:
            weight_page = row // pg.FULL_ROWS
            rows = Int32(pg.FULL_ROWS)
            if weight_page == pg.FULL_PAGES_PER_HALF:
                rows = Int32(1)
            atom = (2 * k_partition + lane // 16 + row) % 8
            start = ((k_partition // 4) * rows + row % pg.FULL_ROWS) * 64 + atom * 8
            first_bank = ctx.page_ptr(0, BFloat16) + half * 16384 + weight_page * 5120 + start
            second_bank = ctx.page_ptr(7, BFloat16) + half * 16384 + weight_page * 5120 + start
            stride = rows * 128
        c0, c1, c2, c3 = Float32(0), Float32(0), Float32(0), Float32(0)
        for chunk in range(5):
            bank = chunk % 2
            weight_ptr_smem = first_bank
            if bank:
                weight_ptr_smem = second_bank
            if warp == 0:
                kv_mark(ctx, chunk, 4)
            cute.arch.mbarrier_wait(ctx.sem(S_WFULL + bank), (chunk // 2) & 1)
            if warp == 0:
                kv_mark(ctx, chunk, 5)
            # Hold this K1024 bank in registers before waiting for the residual.
            # The loader can now overwrite the retired bank with chunk i + 2.
            weights = []
            for step in cutlass.range_constexpr(8):
                weights.append(load_a(weight_ptr_smem + step * stride))
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(S_FREE + bank))
            if chunk >= 3 and lane < 7:
                ctx.finish_page(7 * bank + lane, 1)
            if chunk == 0:
                if ctx.inst(W_REUSE_NORM) == 0:
                    cute.arch.mbarrier_wait(ctx.sem(S_XFULL), 0)
                    self.normalize_tile_input(ctx)
                    if lane < 2:
                        ctx.finish_page(16 + lane, 1)
                mark(ctx, CONSUMER_READY_BASE + warp)
            for step in cutlass.range_constexpr(8):
                a0, a1, a2, a3 = weights[step]
                b0 = Uint32(self.sm_words(input_ptr + chunk * 1024 + step * 128)[0])
                b1 = Uint32(self.sm_words(input_ptr + chunk * 1024 + step * 128 + 8)[0])
                c0, c1, c2, c3 = mma_16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
            if warp == 0:
                kv_mark(ctx, chunk, 6)
        out = cute.make_tensor(ctx.scratch_ptr(Float32), cute.make_layout(256))
        if lane % 4 == 0:
            r = k_partition * 32 + half * 16 + lane // 4
            out[r] = c0
            out[r + 8] = c2
        cute.arch.barrier(barrier_id=1, number_of_threads=512)
        if warp == 0:
            acc = out[lane]
            for k in cutlass.range_constexpr(1, 8):
                acc = acc + out[32 * k + lane]
            out[lane] = acc
            cute.arch.sync_warp()
            self.sm_parallel_epilogue(ctx, model, out)
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(S_DONE))
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
