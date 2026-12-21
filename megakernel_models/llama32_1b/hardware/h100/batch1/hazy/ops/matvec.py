"""Hazy's M16/K2048 projection pipeline on Megatemplate's two instruction slots."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint32

from Megatemplate.copy import bulk_g2s, fence_proxy_async
from Megatemplate.sync import signal_add, wait_ge
from ..dag import ATTENTION, DOWN, LM_HEAD, OUTPUT, QKV, UPGATE
from .attention import attention_consumer, attention_store, kv_producer
from ...ops.primitives import acquire_map, fetch, load_matrix, store_tile, wait_store, tile_offset, unpack

# Slot barriers: gamma, weight-ready[3], weight-free[3], partial-ready[3], partial-free[3].
GAMMA, WEIGHT_READY, WEIGHT_FREE, PARTIAL_READY, PARTIAL_FREE = 0, 1, 4, 7, 10


@cute.jit
def iterations(ctx, op: cutlass.Constexpr):
    n = ctx.inst(3) - ctx.inst(2)
    if cutlass.const_expr(op == UPGATE):
        n = 2 * ctx.inst(2)
    elif cutlass.const_expr(op == LM_HEAD):
        n = ctx.inst(2) - ctx.inst(1)
    return n


@cute.jit
def weight_tile(ctx, i, op: cutlass.Constexpr):
    layer, block, col, slot = ctx.inst(1), ctx.inst(2) + i, Int32(0), Int32(0)
    if cutlass.const_expr(op == OUTPUT):
        slot = Int32(1)
    elif cutlass.const_expr(op == UPGATE):
        slot = 2 + (i & 1)
        block = ctx.inst(3 + i // 2)
    elif cutlass.const_expr(op == DOWN):
        col = ctx.inst(4) * 32
        slot = Int32(4)
    elif cutlass.const_expr(op == LM_HEAD):
        block, layer, slot = ctx.inst(1) + i, Int32(0), Int32(5)
    return layer, block, col, slot


@cute.jit
def load_weights(ctx, m, op: cutlass.Constexpr):
    n = iterations(ctx, op)
    # Match Hazy's loader: one issuing lane, surplus pages released by other lanes.
    if ctx.lane == 0:
        if cutlass.const_expr(op == QKV):
            rope = ctx.scratch_ptr(Float32) + 896
            rope_ready = ctx.sem(13)
            cute.arch.mbarrier_arrive_and_expect_tx(rope_ready, 512)
            bulk_g2s(rope, m.cos.iterator + m.pos * 64, 256, rope_ready)
            bulk_g2s(rope + 64, m.sin.iterator + m.pos * 64, 256, rope_ready)
        if cutlass.const_expr(op == QKV or op == UPGATE or op == LM_HEAD):
            ctx.wait_page(0)
            norm_addr = m.final_norm.iterator.toint()
            if cutlass.const_expr(op == QKV):
                norm_addr = (m.attn_norm.iterator + ctx.inst(1) * 2048).toint()
            elif cutlass.const_expr(op == UPGATE):
                norm_addr = (m.mlp_norm.iterator + ctx.inst(1) * 2048).toint()
            norm = cute.make_ptr(BFloat16, norm_addr, cute.AddressSpace.gmem, assumed_align=16)
            fence_proxy_async()
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(GAMMA), 4096)
            bulk_g2s(ctx.page_ptr(0, BFloat16) + 2048, norm, 4096, ctx.sem(GAMMA))
        for i in range(n):
            stage = i % 3
            if i >= 3:
                cute.arch.mbarrier_wait(ctx.sem(WEIGHT_FREE + stage), ((i // 3) - 1) & 1)
            layer, block, col, slot = weight_tile(ctx, i, op)
            desc = m.maps.iterator + 128 * slot
            sem = ctx.sem(WEIGHT_READY + stage)
            cute.arch.mbarrier_arrive_and_expect_tx(sem, 65536)
            for part in cutlass.range_constexpr(4):
                lid = 1 + stage * 4 + part
                if i < 3:
                    ctx.wait_page(lid)
                fetch(ctx.page_ptr(lid, BFloat16), desc, block * 16, col + part * 8, layer, sem)
    elif ctx.lane >= 1 + 4 * min(n, 3) and ctx.lane < 13:
        ctx.wait_page(ctx.lane)
        ctx.finish_page(ctx.lane, 16)


@cute.jit
def wait_input(ctx, m, op: cutlass.Constexpr):
    layer = ctx.inst(1)
    if cutlass.const_expr(op == QKV):
        if layer > 0:
            wait_ge(m.bar, (layer - 1) * 480 + 5 * 48, 512)
    elif cutlass.const_expr(op == LM_HEAD):
        wait_ge(m.bar, 15 * 480 + 5 * 48, 512)
    elif cutlass.const_expr(op == OUTPUT):
        wait_ge(m.bar, layer * 480 + 2 * 48, 32)
    elif cutlass.const_expr(op == UPGATE):
        wait_ge(m.bar, layer * 480 + 3 * 48, 128)
    else:
        wait_ge(m.bar, layer * 480 + 4 * 48 + ctx.inst(4), 128)


@cute.jit
def matvec_consumer(ctx, m, op: cutlass.Constexpr):
    # Each warp owns 128 input channels. Four adjacent lanes cooperate on a row.
    if ctx.warp == 0 and ctx.lane == 0:
        wait_input(ctx, m, op)
    cute.arch.barrier(barrier_id=1, number_of_threads=512)
    ctx.wait_page(0)
    src_addr = m.hidden.iterator.toint()
    if cutlass.const_expr(op == OUTPUT):
        src_addr = m.attn.iterator.toint()
    elif cutlass.const_expr(op == DOWN):
        src_addr = (m.silu.iterator + ctx.inst(4) * 2048).toint()
    src = cute.make_ptr(BFloat16, src_addr, cute.AddressSpace.gmem, assumed_align=16)
    lane_offset = ctx.warp * 128 + ctx.lane * 4
    act = ctx.page_ptr(0, BFloat16)
    # Coalesce the input once per warp before broadcasting K fragments across rows.
    raw = cute.make_tensor(src + lane_offset, cute.make_layout(4))
    local = cute.make_fragment_like(raw)
    cute.autovec_copy(raw, local)
    cute.autovec_copy(local, cute.make_tensor(act + lane_offset, cute.make_layout(4)))
    cute.arch.sync_warp()
    offset = ctx.warp * 128 + (ctx.lane % 4) * 2
    x = cute.make_rmem_tensor(32, Float32)
    for j in cutlass.range_constexpr(16):
        x[2 * j], x[2 * j + 1] = unpack(cute.recast_ptr(act + offset + j * 8, dtype=Uint32).load())
    if cutlass.const_expr(op == QKV or op == UPGATE or op == LM_HEAD):
        partial = (x.load() * x.load()).reduce(cute.ReductionOp.ADD, Float32(0), 0)
        for b in cutlass.range_constexpr(2):
            partial += cute.arch.shuffle_sync_bfly(partial, offset=1 << b)
        rms = ctx.scratch_ptr(Float32) + 768
        if ctx.lane == 0:
            (rms + ctx.warp).store(partial)
        cute.arch.barrier(barrier_id=1, number_of_threads=512)
        total = Float32(0)
        for w in cutlass.range_constexpr(16):
            total += (rms + w).load()
        inv = cute.math.rsqrt(total * (1 / 2048) + 1e-5, fastmath=True)
        cute.arch.mbarrier_wait(ctx.sem(GAMMA), 0)
        gamma = ctx.page_ptr(0, BFloat16) + 2048 + offset
        for j in cutlass.range_constexpr(16):
            lo, hi = unpack(cute.recast_ptr(gamma + j * 8, dtype=Uint32).load())
            x[2 * j] = x[2 * j] * inv * lo
            x[2 * j + 1] = x[2 * j + 1] * inv * hi
    cute.arch.sync_warp()
    ctx.warp_finish_page(0, 1)
    n = iterations(ctx, op)
    for i in range(n):
        stage, phase = i % 3, (i // 3) & 1
        cute.arch.mbarrier_wait(ctx.sem(WEIGHT_READY + stage), phase)
        if i >= 3:
            cute.arch.mbarrier_wait(ctx.sem(PARTIAL_FREE + stage), phase ^ 1)
        page = ctx.page_ptr(1 + stage * 4 + ctx.warp // 4, BFloat16)
        out = ctx.scratch_ptr(Float32) + stage * 256 + ctx.warp * 16
        low, high = Float32(0), Float32(0)
        for k in cutlass.range_constexpr(8):
            stripe = (ctx.warp % 4) * 2 + k // 4
            col = (k % 4) * 16 + (ctx.lane // 16) * 8
            addr = page + stripe * 1024 + tile_offset(ctx.lane % 16, col)
            a, b, c, d = load_matrix(addr)
            for half_k in cutlass.range_constexpr(2):
                w0, w1 = unpack(a if cutlass.const_expr(half_k == 0) else c)
                w2, w3 = unpack(b if cutlass.const_expr(half_k == 0) else d)
                x0, x1 = x[4 * k + half_k * 2], x[4 * k + half_k * 2 + 1]
                low += w0 * x0 + w1 * x1
                high += w2 * x0 + w3 * x1
        for b in cutlass.range_constexpr(2):
            low += cute.arch.shuffle_sync_bfly(low, offset=1 << b)
            high += cute.arch.shuffle_sync_bfly(high, offset=1 << b)
        if ctx.lane % 4 == 0:
            (out + ctx.lane // 4).store(low)
            (out + ctx.lane // 4 + 8).store(high)
        cute.arch.sync_warp()
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_READY + stage))
            cute.arch.mbarrier_arrive(ctx.sem(WEIGHT_FREE + stage))
            if i >= n - 3:
                for part in cutlass.range_constexpr(4):
                    ctx.finish_page(1 + 4 * stage + part, 1)


@cute.jit
def reduce_rows(ctx, stage):
    subtotal = Float32(0)
    scratch = ctx.scratch_ptr(Float32) + stage * 256 + (ctx.lane % 16)
    for w in cutlass.range_constexpr(16):
        subtotal += (scratch + w * 16).load()
    return subtotal


@cute.jit
def matvec_store(ctx, m, op: cutlass.Constexpr):
    n, layer = iterations(ctx, op), ctx.inst(1)
    for i in range(n):
        stage = i % 3
        cute.arch.mbarrier_wait(ctx.sem(PARTIAL_READY + stage), (i // 3) & 1)
        block = ctx.inst(2) + i
        if cutlass.const_expr(op == UPGATE):
            if i % 2 == 1:
                block = ctx.inst(3 + i // 2)
                gate = reduce_rows(ctx, stage)
                up = reduce_rows(ctx, (i - 1) % 3)
                result = (up * (gate / (1 + cute.math.exp(-gate, fastmath=True)))).to(BFloat16)
                write_output(ctx, m, stage, result, 12, block * 16, False)
                if ctx.lane == 0:
                    wait_store()
                    signal_add(m.bar, layer * 480 + 4 * 48 + block // 128, 1)
                    cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_FREE + (i - 1) % 3))
                    cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_FREE + stage))
        else:
            val = reduce_rows(ctx, stage)
            column, slot = block * 16, Int32(8)
            if cutlass.const_expr(op == QKV):
                pos = m.pos
                slot = Int32(9)
                if block < 160:
                    cute.arch.mbarrier_wait(ctx.sem(13), 0)
                    rope = ctx.scratch_ptr(Float32) + 896 + ((column + ctx.lane) % 64)
                    neighbor = cute.arch.shuffle_sync_bfly(val, offset=1)
                    if ctx.lane % 2 == 0:
                        neighbor = -neighbor
                    val = val * rope.load() + neighbor * (rope + 64).load()
                if block >= 128:
                    slot = 10 + Int32(block >= 160)
                    column = (layer * 16384 + pos) * 512 + column - 2048 - Int32(block >= 160) * 512
            elif cutlass.const_expr(op == LM_HEAD):
                slot, column = Int32(13), (ctx.inst(1) + i) * 16
            write_output(ctx, m, stage, val.to(BFloat16), slot, column, op in (OUTPUT, DOWN))
            if ctx.lane == 0:
                if cutlass.const_expr(op == QKV):
                    wait_store()
                    signal_add(m.bar, layer * 480 + block // 4, 1)
                else:
                    wait_store(True)
                cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_FREE + stage))
    if cutlass.const_expr(op in (OUTPUT, DOWN)):
        if ctx.lane == 0:
            wait_store()
            signal_add(m.bar, layer * 480 + (op - 1) * 48, n)


@cute.jit
def write_output(ctx, m, stage, value, slot, column, add: cutlass.Constexpr):
    scratch = ctx.scratch_ptr(BFloat16) + stage * 512
    cute.arch.sync_warp()
    if ctx.lane < 16:
        (scratch + ctx.lane).store(value)
    fence_proxy_async()
    cute.arch.sync_warp()
    if ctx.lane == 0:
        desc = m.maps.iterator + slot * 128
        store_tile(desc, column, scratch, add)


@cute.jit
def dispatch_matvec(ctx, m, handler: cutlass.Constexpr):
    if ctx.opcode == QKV:
        handler(ctx, m, QKV)
    elif ctx.opcode == OUTPUT:
        handler(ctx, m, OUTPUT)
    elif ctx.opcode == UPGATE:
        handler(ctx, m, UPGATE)
    elif ctx.opcode == DOWN:
        handler(ctx, m, DOWN)
    else:
        handler(ctx, m, LM_HEAD)


class LlamaOps:
    warpgroup_registers = (104, 64)

    @cute.jit
    def release_lid(self, ctx, m, rank):
        lid = Int32(rank)
        if ctx.opcode == ATTENTION:
            lid = (rank + 2) % 13
        else:
            n = ctx.inst(3) - ctx.inst(2)
            if ctx.opcode == UPGATE:
                n = 2 * ctx.inst(2)
            elif ctx.opcode == LM_HEAD:
                n = ctx.inst(2) - ctx.inst(1)
            if n < 3:
                lid = (rank + 1 + 4 * n) % 13
            elif rank > 0:
                lid = 1 + (rank - 1 + 4 * (n % 3)) % 12
        return lid

    @cute.jit
    def init_semaphores_parallel(self, ctx, m):
        count = Int32(1)
        if ctx.opcode != ATTENTION:
            if 4 <= ctx.lane and ctx.lane <= 9:
                count = Int32(16)
        count_sems = 13 + Int32(ctx.opcode == QKV)
        if ctx.lane < count_sems:
            cute.arch.mbarrier_init(ctx.sem(ctx.lane), count)
        return count_sems

    @cute.jit
    def dependent_loader(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(0, 6):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            ctx.release_pages(2, 13)
        else:
            dispatch_matvec(ctx, m, load_weights)

    @cute.jit
    def nondependent_loader(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(6, 8):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            kv_producer(ctx, m)

    @cute.jit
    def consumer(self, ctx, m):
        if ctx.opcode == ATTENTION:
            attention_consumer(ctx, m)
        else:
            dispatch_matvec(ctx, m, matvec_consumer)

    @cute.jit
    def storer(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(8, 15):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            attention_store(ctx, m)
        else:
            dispatch_matvec(ctx, m, matvec_store)
