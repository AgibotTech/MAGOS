"""Split each KV head by 16-token tiles and merge online softmax statistics in FP32."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Uint32, Int32
from Megatemplate import timing as tm
from Megatemplate.copy import fence_dependency_global
from Megatemplate.sync import wait_ge, signal_add, arrive_last
from .primitives import (
    fetch,
    load_matrix,
    mma,
    pack,
    tile_offset,
)


@cute.jit
def tile_range(ctx, pos, partitions: cutlass.Constexpr):
    tiles = pos // 16 + 1
    first, stop = Int32(0), tiles
    if cutlass.const_expr(partitions > 1):
        part = ctx.inst(4)
        first, stop = tiles * part // partitions, tiles * (part + 1) // partitions
    return first, stop


@cute.jit
def kv_producer(ctx, m, partitions: cutlass.Constexpr):
    if ctx.lane == 0:
        layer, head, pos = ctx.inst(1), ctx.inst(2), m.pos
        kmap, vmap = m.maps.iterator + 6 * 128, m.maps.iterator + 7 * 128
        ctx.wait_page(1)
        page = ctx.page_ptr(1, BFloat16)
        first, stop = tile_range(ctx, pos, partitions)
        if cutlass.const_expr(partitions > 1):
            if first == stop:
                # No tile-ready handoff for an empty partition. The acquirer releases it.
                ctx.finish_page(1, 16)
        for step in range(stop - first):
            block = first + step
            stage = step % 16
            if step >= 16:
                cute.arch.mbarrier_wait(ctx.sem(17 + stage), (step // 16 - 1) & 1)
            if block == pos // 16:
                wait_ge(m.bar, layer * 480 + 32 + head, 4)
                wait_ge(m.bar, layer * 480 + 40 + head, 4)
                fence_dependency_global()
            sem = ctx.sem(1 + stage)
            cute.arch.mbarrier_arrive_and_expect_tx(sem, 4096)
            for kind in cutlass.range_constexpr(2):
                desc = kmap if cutlass.const_expr(kind == 0) else vmap
                fetch(
                    page + (2 * stage + kind) * 1024, desc, block * 16, head, layer, sem
                )


@cute.jit
def attention_consumer(ctx, m, partitions: cutlass.Constexpr):
    if ctx.warp < 8:
        layer, head, pos = ctx.inst(1), ctx.inst(2), m.pos
        lane = ctx.lane
        group, pair = lane // 4, (lane % 4) * 2
        if lane < 4:
            wait_ge(m.bar, layer * 480 + head * 4 + lane, 4)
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
        first, stop = tile_range(ctx, pos, partitions)
        if first < stop:
            ctx.wait_page(1)
        for wave in range((stop - first + 7) // 8):
            step = 8 * wave + ctx.warp
            if step < stop - first:
                block = first + step
                stage = step % 16
                phase = (step // 16) & 1
                key = kv + 2 * stage * 1024
                score = cute.make_rmem_tensor(4, Float32)
                score.fill(0.0)
                cute.arch.mbarrier_wait(ctx.sem(1 + stage), phase)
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
                    cute.arch.mbarrier_arrive(ctx.sem(17 + stage))
            # A stage is reused by the same warp after 16 tiles.
        if lane == 0:
            if cutlass.const_expr(partitions == 1):
                ctx.finish_page(1, 2)
            elif first < stop:
                ctx.finish_page(1, 2)
        # Eight warps contribute one online-softmax state for each query.
        scratch = ctx.scratch_ptr(Float32)
        state = scratch + 2048
        if group < 4:
            if pair == 0:
                (state + ctx.warp * 8 + group * 2).store(maximum)
                (state + ctx.warp * 8 + group * 2 + 1).store(denom)
            for n in cutlass.range_constexpr(8):
                fragment = scratch + ctx.warp * 256 + group * 64 + n * 8 + pair
                fragment.store(output[2 * n])
                (fragment + 1).store(output[2 * n + 1])
        cute.arch.barrier(barrier_id=2, number_of_threads=256)
        query, channel = ctx.warp // 2, (ctx.warp % 2) * 32 + lane
        peak = Float32(-1e30)
        for w in cutlass.range_constexpr(8):
            peak = cute.math.max(peak, (state + w * 8 + query * 2).load())
        numerator, denominator = Float32(0), Float32(0)
        for w in cutlass.range_constexpr(8):
            factor = cute.math.exp2(
                (state + w * 8 + query * 2).load() - peak, fastmath=True
            )
            numerator += (scratch + w * 256 + query * 64 + channel).load() * factor
            denominator += (state + w * 8 + query * 2 + 1).load() * factor
        partial = m.partial.iterator + (head * partitions * 4 + query) * 66
        contribution = partial + ctx.inst(4) * 264
        (contribution + channel).store(numerator)
        if channel == 0:
            (contribution + 64).store(peak)
            (contribution + 65).store(denominator)
        cute.arch.barrier(barrier_id=2, number_of_threads=256)
        last_flag = ctx.scratch_ptr(Int32) + 2200
        if ctx.warp == 0 and lane == 0:
            last_flag.store(arrive_last(m.bar, layer * 480 + 336 + head, partitions))
        cute.arch.barrier(barrier_id=2, number_of_threads=256)
        if last_flag.load() != 0:
            peak = Float32(-1e30)
            for part in cutlass.range_constexpr(partitions):
                peak = cute.math.max(peak, (partial + part * 264 + 64).load())
            numerator, denominator = Float32(0), Float32(0)
            for part in cutlass.range_constexpr(partitions):
                factor = cute.math.exp2(
                    (partial + part * 264 + 64).load() - peak, fastmath=True
                )
                numerator += (partial + part * 264 + channel).load() * factor
                denominator += (partial + part * 264 + 65).load() * factor
            (m.attn.iterator + (head * 4 + query) * 64 + channel).store(
                (numerator / denominator).to(BFloat16)
            )
        cute.arch.sync_warp()
        if lane == 0:
            cute.arch.mbarrier_arrive(ctx.sem(0))


@cute.jit
def attention_store(ctx, m, partitions: cutlass.Constexpr):
    cute.arch.mbarrier_wait(ctx.sem(0), 0)
    if ctx.lane == 0:
        if (ctx.scratch_ptr(Int32) + 2200).load() != 0:
            signal_add(m.bar, ctx.inst(1) * 480 + 96, 4)
            ctx.record(tm.T_SIGNAL)
        ctx.finish_page(0, 16)
