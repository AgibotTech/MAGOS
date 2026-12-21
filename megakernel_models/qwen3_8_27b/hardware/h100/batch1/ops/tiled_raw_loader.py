"""Stream BF16 weights into two shared banks, using page copies for packed tiles."""
from ...primitives import weight_ptr
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Int32
from Megatemplate.copy import bulk_g2s, fence_proxy_async
from ... import weights as weight_slots
from ..instructions import (BA_ROWS, OUT_ROWS, OP_QKV, OP_OPROJ, OP_LIN_OUT,
    OP_LMHEAD, OP_DOWN, OP_UPGATE, W_LAYER, W_START, W_CHUNK, W_N_CHUNKS)
from Megatemplate import timing as tm
from .events import PAGE_BASE, NUM_PAGES, PID_BASE
from .events import IMMUTABLE_BEGIN, IMMUTABLE_END, LAUNCHER, kv_mark, mark

from .. import page_layout as pages

K_BANK = pages.K_BANK
ROWS_PER_PAGE = 4
WEIGHT_PAGES = 8  # per bank
ROW_PITCH = K_BANK + 16
S_WFULL, S_FREE = 0, 2


class RawWeightLoader:
    @cute.jit
    def sm_weight(self, ctx, bank, row):
        page = ctx.page_ptr(bank * WEIGHT_PAGES + row // ROWS_PER_PAGE, BFloat16)
        return page + (row % ROWS_PER_PAGE) * ROW_PITCH

    @cute.jit
    def down_page_shape(self, valid):
        # Each 10 KiB page holds 5120 BF16s. The final page can be short.
        rows, count = Int32(pages.FULL_ROWS), Int32(pages.FULL_PAGES)
        if valid == 768:
            rows, count = Int32(pages.ROWS_768), Int32(pages.PAGES_768)
        elif valid == 512:
            rows, count = Int32(pages.ROWS_512), Int32(pages.PAGES_512)
        return rows, count

    @cute.jit
    def down_page(self, ctx, bank, page):
        return ctx.page_ptr(bank * pages.FULL_PAGES + page, BFloat16)

    @cute.jit
    def upgate_page(self, ctx, bank, half, group):
        logical = half * pages.PAGES_PER_HALF + group
        offset = Int32(0)
        if group == pages.FULL_PAGES_PER_HALF:
            # Gate[15] and up[15] each occupy 2 KiB of the same physical page.
            logical = Int32(pages.FULL_PAGES_PER_HALF)
            offset = half * K_BANK
        return ctx.page_ptr(pages.FULL_PAGES * bank + logical, BFloat16) + offset

    @cute.jit
    def weight_row(self, ctx, model, local):
        op, layer, block = ctx.opcode, ctx.inst(W_LAYER), ctx.inst(W_START)
        row = block * self.out_rows(ctx) + local
        stride = Int32(self.dims.hidden)
        address = model.w_lm.iterator.toint()
        if op == OP_LMHEAD:
            address = model.w_lm[(row, None)].iterator.toint()
        else:
            slot = Int32(weight_slots.LIN_QKV)
            if op == OP_QKV:
                slot = Int32(weight_slots.Q)
                if row >= self.dims.q_gate_dim + self.dims.kv_dim:
                    slot = Int32(weight_slots.V)
                    row = row - self.dims.q_gate_dim - self.dims.kv_dim
                elif row >= self.dims.q_gate_dim:
                    slot = Int32(weight_slots.K)
                    row = row - self.dims.q_gate_dim
            elif op == OP_OPROJ:
                slot, stride = Int32(weight_slots.O), Int32(self.dims.q_dim)
            elif op == OP_LIN_OUT:
                slot, stride = Int32(weight_slots.LIN_OUT), Int32(self.dims.linear_value_dim)
            elif op == OP_UPGATE:
                slot = Int32(weight_slots.GATE)
                if local >= OUT_ROWS[OP_UPGATE]:
                    slot = Int32(weight_slots.UP)
                row = block * OUT_ROWS[OP_UPGATE] + local % OUT_ROWS[OP_UPGATE]
            elif op == OP_DOWN:
                slot, stride = Int32(weight_slots.DOWN), Int32(self.dims.inter)
            elif ctx.inst(W_CHUNK) == 1:
                slot = Int32(weight_slots.LIN_Z)
            elif ctx.inst(W_CHUNK) == 2:
                slot = Int32(weight_slots.LIN_B)
                row = block * BA_ROWS + local
                if row >= self.dims.linear_value_heads:
                    slot = Int32(weight_slots.LIN_A)
                    row = row - self.dims.linear_value_heads
            address = (weight_ptr(model, layer, slot) + row * stride).toint()
        return cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def wait_window_page(self, ctx, bank, lane):
        lid = bank * pages.FULL_PAGES + lane
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (LAUNCHER * NUM_PAGES + lid) * 4)
        ctx.wait_page(lid)
        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
            ctx.record(PAGE_BASE + (LAUNCHER * NUM_PAGES + lid) * 4 + 1)
            ctx.record_value(PID_BASE + lid, ctx.pid(lid))

    @cute.jit
    def down_window_loader(self,ctx,model):
        lane = ctx.lane
        stripe = ctx.inst(W_CHUNK)
        row = ctx.inst(W_START) * 32
        base = weight_ptr(model,ctx.inst(W_LAYER),weight_slots.DOWN)
        mark(ctx,IMMUTABLE_BEGIN)
        for k in range(6):
            bank = k % 2
            width = Int32(K_BANK)
            offset = ((stripe * 5 + k) * self.dims.hidden + row) * K_BANK
            if k == 5:
                width = Int32(768)
                if stripe == 2:
                    width = Int32(512)
                offset = self.dims.hidden * (15 * K_BANK + stripe * 768) + row * width
            if k < 2:
                if lane < 7:
                    self.wait_window_page(ctx,bank,lane)
            else:
                cute.arch.mbarrier_wait(ctx.sem(S_FREE+bank), (k//2-1)&1)
            cute.arch.sync_warp()
            fence_proxy_async()
            sem=ctx.sem(S_WFULL+bank)
            if lane==0:
                cute.arch.mbarrier_arrive_and_expect_tx(sem, 64 * width)
            cute.arch.sync_warp()
            kv_mark(ctx,k,2)
            if lane < 4:
                count = 32 * width // 4
                bulk_g2s(ctx.page_ptr(7*bank,BFloat16)+lane*count,base+offset+lane*count,2*count,sem)
            kv_mark(ctx,k,3)
        mark(ctx,IMMUTABLE_END)

    @cute.jit
    def output_window_loader(self,ctx,model):
        lane = ctx.lane
        block = ctx.inst(W_START)
        splits = ctx.inst(W_N_CHUNKS)
        first, end = Int32(pages.ATTENTION_OUTPUT_REGIONS[2][1]), Int32(pages.ATTENTION_OUTPUT_REGIONS[2][2])
        if splits == 4:
            first, end = Int32(pages.ATTENTION_OUTPUT_REGIONS[0][1]), Int32(pages.ATTENTION_OUTPUT_REGIONS[0][2])
        elif splits == 2:
            first, end = Int32(pages.ATTENTION_OUTPUT_REGIONS[1][1]), Int32(pages.ATTENTION_OUTPUT_REGIONS[1][2])
        if ctx.opcode == OP_LIN_OUT:
            first, end = Int32(pages.LINEAR_OUTPUT_REGIONS[3][1]), Int32(pages.LINEAR_OUTPUT_REGIONS[3][2])
            if splits == 8:
                first, end = Int32(pages.LINEAR_OUTPUT_REGIONS[0][1]), Int32(pages.LINEAR_OUTPUT_REGIONS[0][2])
            elif splits == 4:
                first, end = Int32(pages.LINEAR_OUTPUT_REGIONS[1][1]), Int32(pages.LINEAR_OUTPUT_REGIONS[1][2])
            elif splits == 2:
                first, end = Int32(pages.LINEAR_OUTPUT_REGIONS[2][1]), Int32(pages.LINEAR_OUTPUT_REGIONS[2][2])
        count = 6144 // splits
        slot = Int32(weight_slots.O)
        if ctx.opcode == OP_LIN_OUT:
            slot = Int32(weight_slots.LIN_OUT)
        base = weight_ptr(model,ctx.inst(W_LAYER),slot) + first * 32 * 6144 + ctx.inst(W_CHUNK)*count*(end-first)*32
        mark(ctx,IMMUTABLE_BEGIN)
        for k in range((count+1023)//1024):
            bank = k%2
            valid = cute.math.min(Int32(1024),count-k*1024)
            if k < 2:
                if lane < 7:
                    self.wait_window_page(ctx,bank,lane)
            else:
                cute.arch.mbarrier_wait(ctx.sem(S_FREE+bank),(k//2-1)&1)
            cute.arch.sync_warp()
            fence_proxy_async()
            sem=ctx.sem(S_WFULL+bank)
            if lane==0:
                cute.arch.mbarrier_arrive_and_expect_tx(sem,64*valid)
            cute.arch.sync_warp()
            kv_mark(ctx,k,2)
            if lane < 4:
                n=valid*32//4
                off=k*1024*(end-first)*32+(block-first)*32*valid+lane*n
                bulk_g2s(ctx.page_ptr(bank*7,BFloat16)+lane*n,base+off,2*n,sem)
            kv_mark(ctx,k,3)
        mark(ctx,IMMUTABLE_END)

    @cute.jit
    def matvec_nondependent_loader(self,ctx,model):
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        row0 = self.weight_row(ctx, model, ctx.lane)
        mark(ctx,IMMUTABLE_BEGIN)
        index=Int32(0)
        for segment in range(segments):
            part=count-segment*span
            if part>span:
                part=span
            for chunk in range((part+K_BANK-1)//K_BANK):
                valid=part-chunk*K_BANK
                if valid>K_BANK:
                    valid=Int32(K_BANK)
                bank=index%2
                if index<2:
                    page_count = rows // ROWS_PER_PAGE
                    base = bank * WEIGHT_PAGES
                    if ctx.opcode == OP_DOWN:
                        _, page_count = self.down_page_shape(valid)
                        base = bank * pages.FULL_PAGES
                    if ctx.opcode == OP_UPGATE:
                        page_count = Int32(pages.FULL_PAGES)
                        base = bank * pages.FULL_PAGES
                    if ctx.lane < page_count:
                        lid = base + ctx.lane
                        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
                            ctx.record(PAGE_BASE+(LAUNCHER*NUM_PAGES+lid)*4)
                        ctx.wait_page(lid)
                        if cutlass.const_expr(ctx.cfg.records(tm.FINE)):
                            ctx.record(PAGE_BASE+(LAUNCHER*NUM_PAGES+lid)*4+1)
                            ctx.record_value(PID_BASE+lid,ctx.pid(lid))
                    cute.arch.sync_warp()
                kv_mark(ctx,index,0)
                if index>=2:
                    cute.arch.mbarrier_wait(ctx.sem(S_FREE+bank),((index//2)-1)&1)
                kv_mark(ctx,index,1)
                fence_proxy_async()
                kv_mark(ctx,index,2)
                if ctx.opcode == OP_DOWN:
                    rows_per_page, page_count = self.down_page_shape(valid)
                    if ctx.lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_WFULL + bank), 32 * valid * 2)
                    cute.arch.sync_warp()
                    if ctx.lane < page_count:
                        row = ctx.lane * rows_per_page
                        used = rows_per_page
                        if row + used > 32:
                            used = 32 - row
                        stripe = ctx.inst(W_CHUNK)
                        start = (stripe * 5 + chunk) * self.dims.hidden * K_BANK
                        if valid != K_BANK:
                            start = self.dims.hidden * (15 * K_BANK + stripe * 768)
                        offset = start + (ctx.inst(W_START) * 32 + row) * valid
                        src = weight_ptr(model, ctx.inst(W_LAYER), weight_slots.DOWN) + offset
                        bulk_g2s(self.down_page(ctx, bank, ctx.lane), src, used * valid * 2, ctx.sem(S_WFULL + bank))
                elif ctx.opcode == OP_UPGATE:
                    if ctx.lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_WFULL + bank), 32 * K_BANK * 2)
                    cute.arch.sync_warp()
                    if ctx.lane < WEIGHT_PAGES:
                        half, group = ctx.lane // 4, ctx.lane % 4
                        rows_in_page = Int32(pages.FULL_ROWS)
                        if group == pages.FULL_PAGES_PER_HALF:
                            rows_in_page = Int32(1)
                        slot = Int32(weight_slots.GATE)
                        if half == 1:
                            slot = Int32(weight_slots.UP)
                        tile = ctx.inst(W_START)
                        tiles = self.dims.inter // OUT_ROWS[OP_UPGATE]
                        offset = ((chunk * tiles + tile) * 16 + group * pages.FULL_ROWS) * K_BANK
                        src = weight_ptr(model, ctx.inst(W_LAYER), slot) + offset
                        bulk_g2s(self.upgate_page(ctx, bank, half, group), src, rows_in_page * K_BANK * 2, ctx.sem(S_WFULL + bank))
                else:
                    if ctx.lane==0:
                        cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_WFULL+bank),rows*valid*2)
                    cute.arch.sync_warp()
                    col = first + segment * span + chunk * K_BANK
                    if ctx.lane < rows:
                        src = row0 + col
                        bulk_g2s(self.sm_weight(ctx, bank, ctx.lane), src,
                                 valid * 2, ctx.sem(S_WFULL+bank))
                cute.arch.sync_warp()
                kv_mark(ctx,index,3)
                index=index+1
        mark(ctx,IMMUTABLE_END)
