"""Single-partition GQA with BF16 MMA and FP32 online softmax."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Uint32
from Megatemplate.copy import fence_dependency_global, fence_proxy_async
from Megatemplate.sync import wait_ge, signal_add
from ...ops.primitives import (
    fetch,
    load_matrix,
    mma,
    pack,
    tile_offset,
    store_tile,
    wait_store,
)


@cute.jit
def kv_producer(ctx, m):
    if ctx.lane == 0:
        layer, head, pos = ctx.inst(1), ctx.inst(2), m.pos
        kmap, vmap = m.maps.iterator + 6 * 128, m.maps.iterator + 7 * 128
        ctx.wait_page(1)
        page = ctx.page_ptr(1, BFloat16)
        for step in range(pos // 16 + 1):
            block = step
            stage = step % 3
            if step >= 3:
                cute.arch.mbarrier_wait(ctx.sem(7 + 2 * stage), (step // 3 - 1) & 1)
                cute.arch.mbarrier_wait(ctx.sem(8 + 2 * stage), (step // 3 - 1) & 1)
            if block == pos // 16:
                wait_ge(m.bar, layer * 480 + 32 + head, 4)
                wait_ge(m.bar, layer * 480 + 40 + head, 4)
                fence_dependency_global()
            for kind in cutlass.range_constexpr(2):
                sem = ctx.sem(1 + 2 * stage + kind)
                cute.arch.mbarrier_arrive_and_expect_tx(sem, 2048)
                desc = kmap if cutlass.const_expr(kind == 0) else vmap
                fetch(
                    page + (2 * stage + kind) * 1024, desc, block * 16, head, layer, sem
                )


@cute.jit
def attention_consumer(ctx, m):
    if ctx.warp == 0:
        layer, head, pos = ctx.inst(1), ctx.inst(2), m.pos
        lane = ctx.lane
        group, pair = lane // 4, (lane % 4) * 2
        if lane == 0:
            for h in cutlass.range_constexpr(4):
                wait_ge(m.bar, layer * 480 + head * 4 + h, 4)
        cute.arch.sync_warp()
        ctx.wait_page(0)
        qbase = cute.recast_ptr(
            m.q.iterator + (head * 4 + group % 4) * 64, dtype=Uint32
        )
        q = cute.make_rmem_tensor(8, Uint32)
        for i in cutlass.range_constexpr(8):
            q[i] = (qbase + i * 4 + lane % 4).load()
        output = cute.make_rmem_tensor(16, Float32)
        output.fill(0.0)
        maximum, denom = Float32(-1e30), Float32(0)
        kv = ctx.page_ptr(1, BFloat16)
        for step in range(pos // 16 + 1):
            block = step
            stage = step % 3
            phase = (step // 3) & 1
            key = kv + 2 * stage * 1024
            score = cute.make_rmem_tensor(4, Float32)
            score.fill(0.0)
            cute.arch.mbarrier_wait(ctx.sem(1 + 2 * stage), phase)
            for k in cutlass.range_constexpr(4):
                addr = key + tile_offset(lane % 16, k * 16 + (lane // 16) * 8)
                b0, b1, b2, b3 = load_matrix(addr)
                score[0], score[1] = mma(
                    q[2 * k],
                    q[2 * k],
                    q[2 * k + 1],
                    q[2 * k + 1],
                    b0,
                    b2,
                    score[0],
                    score[1],
                )
                score[2], score[3] = mma(
                    q[2 * k],
                    q[2 * k],
                    q[2 * k + 1],
                    q[2 * k + 1],
                    b1,
                    b3,
                    score[2],
                    score[3],
                )
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(7 + 2 * stage))
            largest = maximum
            for j in cutlass.range_constexpr(4):
                token = block * 16 + (j // 2) * 8 + pair + j % 2
                if token > pos:
                    score[j] = Float32(-1e30)
                score[j] = score[j] * (0.125 * 1.44269504089)
                largest = cute.math.max(largest, score[j])
            for shift in cutlass.range_constexpr(2):
                largest = cute.math.max(
                    largest, cute.arch.shuffle_sync_bfly(largest, offset=1 << shift)
                )
            corr = cute.math.exp2(maximum - largest, fastmath=True)
            maximum = largest
            subtotal = Float32(0)
            for j in cutlass.range_constexpr(4):
                score[j] = cute.math.exp2(score[j] - maximum, fastmath=True)
                subtotal += score[j]
            for shift in cutlass.range_constexpr(2):
                subtotal += cute.arch.shuffle_sync_bfly(subtotal, offset=1 << shift)
            denom = denom * corr + subtotal
            a0, a2 = pack(score[0], score[1]), pack(score[2], score[3])
            cute.arch.mbarrier_wait(ctx.sem(2 + 2 * stage), phase)
            value = key + 1024
            for n in cutlass.range_constexpr(4):
                addr = value + tile_offset(lane % 16, n * 16 + (lane // 16) * 8)
                b0, b1, b2, b3 = load_matrix(addr, True)
                output[4 * n], output[4 * n + 1] = mma(
                    a0,
                    a0,
                    a2,
                    a2,
                    b0,
                    b1,
                    output[4 * n] * corr,
                    output[4 * n + 1] * corr,
                )
                output[4 * n + 2], output[4 * n + 3] = mma(
                    a0,
                    a0,
                    a2,
                    a2,
                    b2,
                    b3,
                    output[4 * n + 2] * corr,
                    output[4 * n + 3] * corr,
                )
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(ctx.sem(8 + 2 * stage))
        if lane == 0:
            ctx.finish_page(1, 16)
        out = ctx.page_ptr(0, BFloat16)
        if group < 4:
            for n in cutlass.range_constexpr(8):
                cute.recast_ptr(
                    out + group * 64 + n * 8 + pair, dtype=Uint32
                ).store(pack(output[2 * n] / denom, output[2 * n + 1] / denom))
        fence_proxy_async()
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(0))


@cute.jit
def attention_store(ctx, m):
    cute.arch.mbarrier_wait(ctx.sem(0), 0)
    if ctx.lane == 0:
        desc = m.maps.iterator + 14 * 128
        src = ctx.page_ptr(0, BFloat16)
        for h in cutlass.range_constexpr(4):
            store_tile(desc, ctx.inst(2) * 256 + h * 64, src + h * 64)
        wait_store()
        signal_add(m.bar, ctx.inst(1) * 480 + 2 * 48, 4)
        ctx.finish_page(0, 16)
