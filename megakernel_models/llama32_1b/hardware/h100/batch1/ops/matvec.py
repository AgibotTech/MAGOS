"""Hazy's M16/K2048 projection pipeline on Megatemplate's two instruction slots."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Uint32

from Megatemplate import timing as tm
from Megatemplate.copy import bulk_g2s, fence_proxy_async
from Megatemplate.sync import signal_add, wait_ge
from ..dag import ATTENTION, DOWN, LM_HEAD, OUTPUT, QKV, UPGATE
from .attention import attention_consumer, attention_store, kv_producer
from .primitives import (
    project_mma,
    prefetch_weight,
    acquire_map,
    load_matrix,
    store_tile,
    wait_store,
    tile_offset,
)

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
def weight_payload(ctx, m, i, op: cutlass.Constexpr):
    """Address of one packed M16 x K2048 BF16 tile."""
    layer, block, col, slot = weight_tile(ctx, i, op)
    rows_per_layer = (
        192
        if cutlass.const_expr(op == QKV)
        else 512 if cutlass.const_expr(op == UPGATE) else 128
    )
    packed_block = layer * rows_per_layer + block
    columns = 8192 if cutlass.const_expr(op == DOWN) else 2048
    base = cute.make_ptr(
        BFloat16, m.weight_ptrs[slot], cute.AddressSpace.gmem, assumed_align=128
    )
    return base + packed_block * (columns * 16) + col * 1024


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
            norm_addr = m.final_norm.iterator.toint()
            if cutlass.const_expr(op == QKV):
                norm_addr = (m.attn_norm.iterator + ctx.inst(1) * 2048).toint()
            elif cutlass.const_expr(op == UPGATE):
                norm_addr = (m.mlp_norm.iterator + ctx.inst(1) * 2048).toint()
            norm = cute.make_ptr(
                BFloat16, norm_addr, cute.AddressSpace.gmem, assumed_align=16
            )
            fence_proxy_async()
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(GAMMA), 4096)
            bulk_g2s(
                (ctx.scratch_ptr(BFloat16) + 2048) + 2048, norm, 4096, ctx.sem(GAMMA)
            )
        for i in range(n):
            stage = i % 3
            if i >= 3:
                cute.arch.mbarrier_wait(
                    ctx.sem(WEIGHT_FREE + stage), ((i // 3) - 1) & 1
                )
            payload = weight_payload(ctx, m, i, op)
            sem = ctx.sem(WEIGHT_READY + stage)
            cute.arch.mbarrier_arrive_and_expect_tx(sem, 65536)
            if i < 3:
                ctx.wait_page(stage)
            bulk_g2s(
                ctx.page_ptr(stage, BFloat16),
                payload,
                65536,
                sem,
                cache_policy="evict_first",
            )
    elif min(n, 3) <= ctx.lane and ctx.lane < 3:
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
    # Each warp owns 256 input channels. Four adjacent lanes cooperate on a row.
    if ctx.warp == 0 and ctx.lane == 0:
        ctx.record(tm.T_DEP_WAIT, 0)
        wait_input(ctx, m, op)
        ctx.record(tm.T_DEP_WAIT, 1)
    cute.arch.barrier(barrier_id=1, number_of_threads=256)
    src_addr = m.hidden.iterator.toint()
    if cutlass.const_expr(op == OUTPUT):
        src_addr = m.attn.iterator.toint()
    elif cutlass.const_expr(op == DOWN):
        src_addr = (m.silu.iterator + ctx.inst(4) * 2048).toint()
    dtype = Float32 if cutlass.const_expr(op in (QKV, UPGATE, LM_HEAD)) else BFloat16
    src = cute.make_ptr(dtype, src_addr, cute.AddressSpace.gmem, assumed_align=16)
    start = ctx.warp * 256 + ctx.lane * 8
    act = ctx.scratch_ptr(BFloat16) + 2048
    raw = cute.make_tensor(src + start, cute.make_layout(8))
    inp = cute.make_fragment_like(raw)
    cute.autovec_copy(raw, inp)
    local = cute.make_rmem_tensor(8, BFloat16)
    if cutlass.const_expr(op in (QKV, UPGATE, LM_HEAD)):
        x = inp.load()
        subtotal = (x * x).reduce(cute.ReductionOp.ADD, Float32(0), 0)
        for shift in cutlass.range_constexpr(5):
            subtotal += cute.arch.shuffle_sync_bfly(subtotal, offset=1 << shift)
        rms = ctx.scratch_ptr(Float32) + 768
        if ctx.lane == 0:
            (rms + ctx.warp).store(subtotal)
        cute.arch.barrier(barrier_id=1, number_of_threads=256)
        total = Float32(0)
        for w in cutlass.range_constexpr(8):
            total += (rms + w).load()
        inv = cute.math.rsqrt(total * (1 / 2048) + 1e-5, fastmath=True)
        cute.arch.mbarrier_wait(ctx.sem(GAMMA), 0)
        gamma = cute.make_tensor(act + 2048 + start, cute.make_layout(8))
        gains = cute.make_fragment_like(gamma)
        cute.autovec_copy(gamma, gains)
        local.store((x * inv * gains.load().to(Float32)).to(BFloat16))
    else:
        local.store(inp.load())
    cute.autovec_copy(local, cute.make_tensor(act + start, cute.make_layout(8)))
    cute.arch.sync_warp()
    offset = ctx.warp * 256 + (ctx.lane % 4) * 2
    packed = cute.make_rmem_tensor(32, Uint32)
    for j in cutlass.range_constexpr(32):
        packed[j] = cute.recast_ptr(act + offset + j * 8, dtype=Uint32).load()
    n = iterations(ctx, op)
    for i in range(n):
        stage, phase = i % 3, (i // 3) & 1
        cute.arch.mbarrier_wait(ctx.sem(WEIGHT_READY + stage), phase)
        if i >= 3:
            cute.arch.mbarrier_wait(ctx.sem(PARTIAL_FREE + stage), phase ^ 1)
        page = ctx.page_ptr(stage, BFloat16)
        out = ctx.scratch_ptr(Float32) + stage * 256 + ctx.warp * 16
        low, high = Float32(0), Float32(0)
        for k in cutlass.range_constexpr(16):
            stripe = ctx.warp * 4 + k // 4
            col = (k % 4) * 16 + (ctx.lane // 16) * 8
            addr = page + stripe * 1024 + tile_offset(ctx.lane % 16, col)
            a, b, c, d = load_matrix(addr)
            low, high = project_mma(
                a, b, c, d, packed[2 * k], packed[2 * k + 1], low, high, initial=(k == 0)
            )
        if ctx.lane % 4 == 0:
            (out + ctx.lane // 4).store(low)
            (out + ctx.lane // 4 + 8).store(high)
        cute.arch.sync_warp()
        if ctx.lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_READY + stage))
            cute.arch.mbarrier_arrive(ctx.sem(WEIGHT_FREE + stage))
            if i >= n - 3:
                ctx.finish_page(stage, 2)


@cute.jit
def reduce_rows(ctx, stage):
    subtotal = Float32(0)
    scratch = ctx.scratch_ptr(Float32) + stage * 256 + (ctx.lane % 16)
    for w in cutlass.range_constexpr(4):
        subtotal += (scratch + (ctx.lane // 16 * 4 + w) * 16).load()
    subtotal += cute.arch.shuffle_sync_bfly(subtotal, offset=16)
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
                result = (up * (gate / (1 + cute.math.exp(-gate, fastmath=True)))).to(
                    BFloat16
                )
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
                    column = (
                        (layer * 16384 + pos) * 512
                        + column
                        - 2048
                        - Int32(block >= 160) * 512
                    )
            elif cutlass.const_expr(op == LM_HEAD):
                slot, column = Int32(13), (ctx.inst(1) + i) * 16
            if cutlass.const_expr(op in (OUTPUT, DOWN)):
                write_output(ctx, m, stage, val, slot, column, True)
            else:
                write_output(ctx, m, stage, val.to(BFloat16), slot, column, False)
            if ctx.lane == 0:
                if cutlass.const_expr(op == QKV):
                    # A head is ready after all four M16 writes are globally visible.
                    if i == n - 1 or block % 4 == 3:
                        wait_store()
                        signal_add(
                            m.bar, layer * 480 + block // 4, min(i + 1, block % 4 + 1)
                        )
                        ctx.record(tm.T_SIGNAL)
                    else:
                        wait_store(True)
                else:
                    wait_store(True)
                cute.arch.mbarrier_arrive(ctx.sem(PARTIAL_FREE + stage))
    if cutlass.const_expr(op in (OUTPUT, DOWN)):
        if ctx.lane == 0:
            wait_store()
            signal_add(m.bar, layer * 480 + (op - 1) * 48, n)
            ctx.record(tm.T_SIGNAL)


@cute.jit
def write_output(ctx, m, stage, value, slot, column, add: cutlass.Constexpr):
    # Reuse the reduced partials at the same 1 KiB stage stride.
    if cutlass.const_expr(add):
        scratch = ctx.scratch_ptr(Float32) + stage * 256
    else:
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
    warpgroup_registers = (168, 96)

    def __init__(self, partitions=1):
        self.partitions = partitions

    @cute.jit
    def release_lid(self, ctx, m, rank):
        lid = Int32(rank)
        if ctx.opcode == ATTENTION:
            lid = (rank + 2) % 3
        else:
            n = ctx.inst(3) - ctx.inst(2)
            if ctx.opcode == UPGATE:
                n = 2 * ctx.inst(2)
            elif ctx.opcode == LM_HEAD:
                n = ctx.inst(2) - ctx.inst(1)
            lid = (rank + n) % 3
        return lid

    @cute.jit
    def init_semaphores_parallel(self, ctx, m):
        count = Int32(1)
        if ctx.opcode != ATTENTION:
            if 4 <= ctx.lane and ctx.lane <= 9:
                count = Int32(8)
        count_sems = 13 + Int32(ctx.opcode == QKV)
        if ctx.opcode == ATTENTION:
            count_sems = Int32(33)
            if ctx.lane == 0:
                count = Int32(8)
        if ctx.lane < count_sems:
            cute.arch.mbarrier_init(ctx.sem(ctx.lane), count)
        if ctx.opcode == ATTENTION and ctx.lane == 0:
            cute.arch.mbarrier_init(ctx.sem(32), 1)
        return count_sems

    @cute.jit
    def dependent_loader(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(0, 6):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            ctx.release_pages(2, 3)
        else:
            dispatch_matvec(ctx, m, load_weights)

    @cute.jit
    def nondependent_loader(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(6, 8):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            kv_producer(ctx, m, self.partitions)
        elif ctx.opcode == DOWN:
            # Up/gate produces the four K banks in order on this plan.
            # Warm only the first tile. The normal loader still owns the page.
            if ctx.lane == 0 and ctx.inst(4) >= 2:
                prefetch_weight(weight_payload(ctx, m, Int32(0), DOWN))

    @cute.jit
    def consumer(self, ctx, m):
        if ctx.opcode == ATTENTION:
            attention_consumer(ctx, m, self.partitions)
        else:
            dispatch_matvec(ctx, m, matvec_consumer)

    @cute.jit
    def storer(self, ctx, m):
        if ctx.q == 0 and ctx.lane == 0:
            for slot in cutlass.range_constexpr(8, 15):
                acquire_map(m.maps.iterator + slot * 128)
        if ctx.opcode == ATTENTION:
            attention_store(ctx, m, self.partitions)
        else:
            dispatch_matvec(ctx, m, matvec_store)
