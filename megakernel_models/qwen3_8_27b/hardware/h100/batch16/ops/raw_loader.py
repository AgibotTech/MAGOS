"""Stream contiguous M16-by-K8 weight tiles from packed checkpoint storage."""
from ...primitives import weight_ptr
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Int32
from Megatemplate.copy import bulk_g2s, fence_proxy_async
from ... import weights as weight_slots
from ..instructions import (BATCH, BA_ROWS, WEIGHT_STRIPE_K, OP_QKV, OP_OPROJ, OP_LIN_OUT,
    OP_LMHEAD, OP_LIN_IN, OP_DOWN, OP_UPGATE, W_LAYER, W_START, W_CHUNK)
from .events import IMMUTABLE_BEGIN, IMMUTABLE_END, LAUNCHER, kv_mark, mark, page_wait

K_BANK = 512
COPY_PIECES = K_BANK // WEIGHT_STRIPE_K
ROWS_PER_PAGE = 16 if BATCH == 16 else 8
WEIGHT_PAGES = 64 // ROWS_PER_PAGE
S_WFULL, S_FREE = 3, 7


class RawWeightLoader:
    @cute.jit
    def weight_row(self, ctx, model, local):
        op, layer, block = ctx.opcode, ctx.inst(W_LAYER), ctx.inst(W_START)
        row = block * 64 + local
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
                if local >= 32:
                    slot = Int32(weight_slots.UP)
                row = block * 32 + local % 32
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
    def matvec_nondependent_loader(self, ctx, model):
        first, count, span, rows, segments, banks = self.sm_geometry(ctx)
        reader = ctx.lane % (rows // 16)
        piece = ctx.lane // (rows // 16)
        source = self.weight_row(ctx, model, reader * 16)
        op = ctx.opcode
        # Each cluster stores the same K bank of adjacent M16 tiles together.
        address_offset = Int32(0)
        multiplier = Int32(1)
        if (
            op == OP_DOWN
            or op == OP_LMHEAD
            or op == OP_UPGATE
            or op == OP_OPROJ
            or op == OP_LIN_OUT
            or (op == OP_LIN_IN and ctx.inst(W_CHUNK) < 2)
            or (op == OP_QKV and ctx.inst(W_START) * 64 < self.dims.q_gate_dim)
        ):
            groups = Int32(64)
            if op == OP_LMHEAD:
                groups = Int32(32)
            group = (ctx.inst(W_START) * 4 + reader) % groups
            if op == OP_UPGATE:
                group = (ctx.inst(W_START) * 2 + reader % 2) % groups
            stride = count
            if op == OP_DOWN:
                stride = Int32(self.dims.inter)
            address_offset = group * 16 * (WEIGHT_STRIPE_K - stride)
            multiplier = groups
        source = source + address_offset
        mark(ctx, IMMUTABLE_BEGIN)
        index = Int32(0)
        for segment in range(segments):
            part = count - segment * span
            if part > span:
                part = span
            for chunk in range((part + K_BANK - 1) // K_BANK):
                valid = part - chunk * K_BANK
                if valid > K_BANK:
                    valid = Int32(K_BANK)
                bank = index % 2
                if index < 2:
                    for lid in cutlass.range_constexpr(WEIGHT_PAGES):
                        page_wait(ctx, bank * WEIGHT_PAGES + lid, LAUNCHER)
                kv_mark(ctx, index, 0)
                if index >= 2:
                    cute.arch.mbarrier_wait(
                        ctx.sem(S_FREE + bank), ((index // 2) - 1) & 1
                    )
                kv_mark(ctx, index, 1)
                fence_proxy_async()
                kv_mark(ctx, index, 2)
                if ctx.lane == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        ctx.sem(S_WFULL + bank), rows * valid * 2
                    )
                cute.arch.sync_warp()
                col = first + segment * span + chunk * K_BANK
                if ctx.lane < rows // 16 * COPY_PIECES:
                    # Clustered banks split on K64 boundaries. The K/V and
                    # B/A arithmetic tails use contiguous unclustered storage.
                    sub = valid // COPY_PIECES
                    section = piece * sub
                    col = col + section
                    dest = ctx.page_ptr(bank * WEIGHT_PAGES + reader, BFloat16) + section * 16
                    stripe, offset = col // WEIGHT_STRIPE_K, col % WEIGHT_STRIPE_K
                    address = source + (stripe * WEIGHT_STRIPE_K * multiplier + offset) * 16
                    bulk_g2s(dest, address, sub * 32, ctx.sem(S_WFULL + bank), cache_policy="evict_last")
                cute.arch.sync_warp()
                kv_mark(ctx, index, 3)
                index = index + 1
        mark(ctx, IMMUTABLE_END)
