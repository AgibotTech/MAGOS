"""Dense BF16 projection rows streamed through four two-row slots.

Four consumer warps reduce each row in FP32. Hidden projections use 2560
columns; O/linear-out chunks use 2048 and Down chunks 2304. A partial final
vector round is predicated. Shared pages have padding; checkpoint rows do not.
"""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32

from Megatemplate.copy import bulk_g2s, fence_proxy_async, fence_dependency_global
from Megatemplate.sync import arrive_last, signal_tile, wait_header
from ..instructions import (
    OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT,
    BA_HEADS, OPROJ_CHUNKS, LIN_OUT_CHUNKS, OUT_ROWS, RING_SLOTS, ROWS_PER_SLOT, RING_ROWS,
    W_LAYER, W_START, W_CHUNK, W_RED_BASE, W_N_CHUNKS,
)
from .common import _bf
from .events import (
    MV_INPUT, MV_CONST, MV_DONE, RING_FULL, RING_EMPTY, MV_SEMAPHORES,
    SCRATCH_OUT, SCRATCH_RMS, SCRATCH_RESIDUAL, MAX_TILE_ROWS, NUM_PAGES, SPARE_FIRST,
    LOADER_COPY_BEGIN, IMMUTABLE_BEGIN, IMMUTABLE_END, STORE_BEGIN, STORE_END, SIGNAL,
    CONSUMER_READY_BASE, CONSUMER_MATH_END_BASE, RMS_BEGIN, RMS_END,
    LOADER, LAUNCHER, STORER, mark, page_wait, page_release,
)

ROW = 2560                       # actual dense BF16 row, without padding
ROW_BYTES = 2 * ROW              # one page
QUARTERS = 4                     # consumer warps sharing one row
VEC = 8                          # BF16 elements per 16 B vector
CONSUMER_BARRIER = 1             # named barrier id; 0 is __syncthreads
MAX_QUARTER_VECS = (ROW // QUARTERS // VEC + 31) // 32
assert OPROJ_CHUNKS == LIN_OUT_CHUNKS            # one shared mix_part reduction
MIX_CHUNKS = OPROJ_CHUNKS


def contraction(dims, op, chunks=False):
    """Elements of one weight row this opcode contracts over (its K), and how
    many chunks tile the full row.

    Unlike the Qwen3 dense backends, K is NOT the page width for every opcode
    here: `hidden` is 2560 but `q_dim`/`linear_value_dim` are 4096 and `inter`
    is 9216, which is not a multiple of 5120. A chunk must still fit one page
    and leave each quarter a whole number of 16 B vectors.
    """
    if op in (OP_QKV, OP_UPGATE, OP_LMHEAD, OP_LIN_IN):
        k, n = dims.hidden, 1
    elif op == OP_OPROJ:
        k, n = dims.q_dim // 2, 2
    elif op == OP_LIN_OUT:
        k, n = dims.linear_value_dim // 2, 2
    elif op == OP_DOWN:
        k, n = dims.down_chunk, dims.n_down_chunks
    else:
        raise ValueError(f'opcode {op} is not a matvec')
    if k * n != {OP_QKV: dims.hidden, OP_UPGATE: dims.hidden, OP_LMHEAD: dims.hidden,
                 OP_LIN_IN: dims.hidden, OP_OPROJ: dims.q_dim,
                 OP_LIN_OUT: dims.linear_value_dim, OP_DOWN: dims.inter}[op]:
        raise ValueError(f'opcode {op} chunks do not tile its row')
    if 2 * k > ROW_BYTES or (k // QUARTERS) % VEC:
        raise ValueError(f'opcode {op} chunk of {k} does not fit a page in whole vectors')
    return (k, n) if chunks else k


@cute.jit
def is_rms(op):
    """Opcodes that normalise their input in place before the matvec."""
    return (op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD or op == OP_LIN_IN)


@cute.jit
def ring_rows_of(op, ba_rows: cutlass.Constexpr):
    """Weight rows this instruction streams. OP_LIN_IN chunk 2 is the only one
    whose count depends on a payload word, so the caller passes `ba_rows`
    (2 * value heads) and this returns it when the chunk selects the scalars."""
    rows = Int32(OUT_ROWS[OP_QKV])
    if op == OP_UPGATE:
        rows = Int32(2 * OUT_ROWS[OP_UPGATE])
    elif op == OP_LMHEAD:
        rows = Int32(OUT_ROWS[OP_LMHEAD])
    return rows


class MatvecRoles:
    @cute.jit
    def row_elements(self, ctx):
        """This instruction's contraction width K, as a runtime Int32.

        The widths are compile-time constants per opcode (contraction()), but
        the opcode itself is a runtime word, so this selects by branch.
        """
        d, op = self.dims, ctx.opcode
        k = Int32(contraction(d, OP_QKV))
        if op == OP_OPROJ:
            k = Int32(contraction(d, OP_OPROJ))
        elif op == OP_LIN_OUT:
            k = Int32(contraction(d, OP_LIN_OUT))
        elif op == OP_DOWN:
            k = Int32(contraction(d, OP_DOWN))
        return k

    @cute.jit
    def row_bytes(self, ctx):
        return self.row_elements(ctx) * 2

    @cute.jit
    def matvec_init(self, ctx):
        cute.arch.mbarrier_init(ctx.sem(MV_INPUT), 1)
        cute.arch.mbarrier_init(ctx.sem(MV_CONST), 1)
        cute.arch.mbarrier_init(ctx.sem(MV_DONE), self.cfg.consumer_warps)
        for s in cutlass.range_constexpr(RING_SLOTS):
            cute.arch.mbarrier_init(ctx.sem(RING_FULL + s), 1)
        cute.arch.mbarrier_init(ctx.sem(RING_EMPTY), self.cfg.consumer_warps)
        return Int32(MV_SEMAPHORES)

    @cute.jit
    def residual_ptr(self, ctx):
        return ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2

    @cute.jit
    def matvec_dependent_loader(self, ctx, model):
        """Input activation (and residual rows) after their producers published."""
        d = self.dims
        op, block = ctx.opcode, ctx.inst(W_START)
        rows = OUT_ROWS[OP_OPROJ]
        wait_header(ctx, model.bar)
        page_wait(ctx, 0, LOADER)
        fence_proxy_async()
        mark(ctx, LOADER_COPY_BEGIN)
        if ctx.lane == 0:
            fence_dependency_global()
            # Each opcode contracts over its own K (contraction()); a chunked
            # opcode reads chunk `W_CHUNK` of its activation, stride K.
            nbytes = self.row_bytes(ctx)
            chunk = ctx.inst(W_CHUNK)
            if op == OP_OPROJ:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_INPUT), nbytes + rows * 2)
                bulk_g2s(ctx.page_ptr(0, BFloat16),
                         model.attn_out.iterator + chunk * contraction(d, OP_OPROJ),
                         nbytes, ctx.sem(MV_INPUT))
                bulk_g2s(self.residual_ptr(ctx), model.hidden.iterator + block * rows,
                         rows * 2, ctx.sem(MV_INPUT))
            elif op == OP_LIN_OUT:
                # The gated-norm output lives in lin_core, one value_dim vector.
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_INPUT), nbytes + rows * 2)
                bulk_g2s(ctx.page_ptr(0, BFloat16),
                         model.lin_core.iterator + chunk * contraction(d, OP_LIN_OUT),
                         nbytes, ctx.sem(MV_INPUT))
                bulk_g2s(self.residual_ptr(ctx), model.hidden.iterator + block * rows,
                         rows * 2, ctx.sem(MV_INPUT))
            elif op == OP_DOWN:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_INPUT), nbytes + rows * 2)
                bulk_g2s(ctx.page_ptr(0, BFloat16),
                         model.silu_out.iterator + chunk * contraction(d, OP_DOWN),
                         nbytes, ctx.sem(MV_INPUT))
                bulk_g2s(self.residual_ptr(ctx), model.hidden.iterator + block * rows,
                         rows * 2, ctx.sem(MV_INPUT))
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_INPUT), nbytes)
                bulk_g2s(ctx.page_ptr(0, BFloat16), model.hidden.iterator,
                         nbytes, ctx.sem(MV_INPUT))

    @cute.jit
    def issue_row(self, ctx, model, op, layer, block, r, dst, bar):
        """Lane 0: one complete dense BF16 weight row r of this instruction.

        The MLP and linear [q;k;v] stacks are split into Int32-safe layer
        groups, so a row is addressed as (group, row within group).
        """
        d = self.dims
        if op == OP_QKV:
            slot = self.full_slot(layer)
            bulk_g2s(dst, model.w_qkv[(slot, block * OUT_ROWS[OP_QKV] + r, None)].iterator,
                     ROW_BYTES, bar)
        elif op == OP_OPROJ:
            slot = self.full_slot(layer)
            k = contraction(d, OP_OPROJ)
            bulk_g2s(dst, model.w_o[(slot, block * OUT_ROWS[OP_OPROJ] + r, None)].iterator
                     + ctx.inst(W_CHUNK) * k, 2 * k, bar)
        elif op == OP_UPGATE:
            # The MLP stacks are split into Int32-safe layer groups. `g` is a
            # runtime value, so a Python index into the tuple is impossible:
            # unroll the groups statically and let the runtime pick the branch.
            row = self.mlp_row(layer)
            for group in cutlass.range_constexpr(len(model.w_gate)):
                if self.mlp_is_group(layer, group):
                    if r < OUT_ROWS[OP_UPGATE]:
                        bulk_g2s(dst, model.w_gate[group][
                            (row, block * OUT_ROWS[OP_UPGATE] + r, None)].iterator, ROW_BYTES, bar)
                    else:
                        bulk_g2s(dst, model.w_up[group][
                            (row, block * OUT_ROWS[OP_UPGATE] + r - OUT_ROWS[OP_UPGATE],
                             None)].iterator, ROW_BYTES, bar)
        elif op == OP_DOWN:
            row = self.mlp_row(layer)
            for group in cutlass.range_constexpr(len(model.w_down)):
                if self.mlp_is_group(layer, group):
                    bulk_g2s(dst, model.w_down[group][
                        (row, block * OUT_ROWS[OP_DOWN] + r, None)].iterator
                        + ctx.inst(W_CHUNK) * d.down_chunk,
                        2 * contraction(d, OP_DOWN), bar)
        elif op == OP_LIN_IN:
            slot = self.linear_slot(layer)
            if ctx.inst(W_CHUNK) == 2:
                # Rows 0..heads-1 are in_proj_b, heads..2*heads-1 in_proj_a.
                heads = BA_HEADS
                if r < heads:
                    bulk_g2s(dst, model.w_lin_b[(slot, block * heads + r, None)].iterator, ROW_BYTES, bar)
                else:
                    bulk_g2s(dst, model.w_lin_a[(slot, block * heads + r - heads, None)].iterator,
                             ROW_BYTES, bar)
            elif ctx.inst(W_CHUNK) == 0:
                row = self.lin_qkv_row(layer)
                for group in cutlass.range_constexpr(len(model.w_lin_qkv)):
                    if self.lin_qkv_is_group(layer, group):
                        bulk_g2s(dst, model.w_lin_qkv[group][
                            (row, block * OUT_ROWS[OP_LIN_IN] + r, None)].iterator,
                            ROW_BYTES, bar)
            else:
                bulk_g2s(dst, model.w_lin_z[(slot, block * OUT_ROWS[OP_LIN_IN] + r, None)].iterator,
                         ROW_BYTES, bar)
        elif op == OP_LIN_OUT:
            slot = self.linear_slot(layer)
            k = contraction(d, OP_LIN_OUT)
            bulk_g2s(dst, model.w_lin_out[(slot, block * OUT_ROWS[OP_LIN_OUT] + r, None)].iterator
                     + ctx.inst(W_CHUNK) * k, 2 * k, bar)
        else:
            bulk_g2s(dst, model.w_lm[(block * OUT_ROWS[OP_LMHEAD] + r, None)].iterator,
                     ROW_BYTES, bar)

    @cute.jit
    def matvec_nondependent_loader(self, ctx, model):
        """Norm constants and the weight ring; no activation dependency."""
        op, layer, block = ctx.opcode, ctx.inst(W_LAYER), ctx.inst(W_START)
        mark(ctx, IMMUTABLE_BEGIN)
        if is_rms(op):
            page_wait(ctx, 1, LAUNCHER)
            fence_proxy_async()
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_CONST), ROW_BYTES)
                if op == OP_LMHEAD:
                    bulk_g2s(ctx.page_ptr(1, BFloat16), model.ln_final.iterator,
                             ROW_BYTES, ctx.sem(MV_CONST))
                elif op == OP_UPGATE:
                    bulk_g2s(ctx.page_ptr(1, BFloat16), model.ln_mlp[(layer, None)].iterator,
                             ROW_BYTES, ctx.sem(MV_CONST))
                else:
                    bulk_g2s(ctx.page_ptr(1, BFloat16), model.ln_attn[(layer, None)].iterator,
                             ROW_BYTES, ctx.sem(MV_CONST))
        rows_total = ring_rows_of(op, 2 * BA_HEADS)
        if op == OP_LIN_IN:
            if ctx.inst(W_CHUNK) == 2:
                rows_total = Int32(2 * BA_HEADS)
        for g in range(rows_total // ROWS_PER_SLOT):
            s = g % RING_SLOTS
            k = g // RING_SLOTS
            if k == 0:
                for i in cutlass.range_constexpr(ROWS_PER_SLOT):
                    page_wait(ctx, 2 + ROWS_PER_SLOT * s + i, LAUNCHER)
            else:
                cute.arch.mbarrier_wait(ctx.sem(RING_EMPTY), (k - 1) & 1)
            fence_proxy_async()
            if ctx.lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    ctx.sem(RING_FULL + s), ROWS_PER_SLOT * self.row_bytes(ctx))
                for i in cutlass.range_constexpr(ROWS_PER_SLOT):
                    self.issue_row(ctx, model, op, layer, block,
                                   k * RING_ROWS + ROWS_PER_SLOT * s + i,
                                   ctx.page_ptr(2 + ROWS_PER_SLOT * s + i, BFloat16),
                                   ctx.sem(RING_FULL + s))
            cute.arch.sync_warp()
        mark(ctx, IMMUTABLE_END)

    @cute.jit
    def rms_in_place(self, ctx):
        """ALL CONSUMER WARPS: page 0 = bf16((x * rstd) * (1 + w)), fp32 throughout.

        5120 elements are 640 16 B vectors; 16 warps take 40 each, which is 32
        lanes plus 8, so every warp runs two static rounds and the second one
        predicates on the lane. The partial sums join in warp order through
        scratch, exactly as the dense backends do, so the reduction order is
        fixed and reproducible.
        """
        d, warp, lane = self.dims, ctx.warp, ctx.lane
        cute.arch.mbarrier_wait(ctx.sem(MV_CONST), 0)
        if warp == 0:
            mark(ctx, RMS_BEGIN)
        x = cute.zipped_divide(ctx.page_tensor(0, BFloat16, cute.make_layout(ROW)), (8,))
        w = cute.zipped_divide(ctx.page_tensor(1, BFloat16, cute.make_layout(ROW)), (8,))
        partial = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_RMS // 4,
                                   cute.make_layout(self.cfg.consumer_warps))
        per = ROW // 8 // self.cfg.consumer_warps        # 40 vectors per warp
        rounds = (per + 31) // 32                        # 2
        ss = Float32(0.0)
        for j in cutlass.range_constexpr(rounds):
            if lane + 32 * j < per:
                v = warp * per + lane + 32 * j
                xf = cute.make_fragment_like(x[(None, v)])
                cute.autovec_copy(x[(None, v)], xf)
                xv = xf.load().to(Float32)
                ss = ss + (xv * xv).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        ss = cute.arch.warp_reduction_sum(ss)
        if lane == 0:
            partial[warp] = ss
        cute.arch.barrier(barrier_id=CONSUMER_BARRIER,
                          number_of_threads=32 * self.cfg.consumer_warps)
        total = Float32(0.0)
        for i in cutlass.range_constexpr(self.cfg.consumer_warps):
            total = total + partial[i]
        rstd = cute.math.rsqrt(total / ROW + d.eps)
        for j in cutlass.range_constexpr(rounds):
            if lane + 32 * j < per:
                v = warp * per + lane + 32 * j
                xf = cute.make_fragment_like(x[(None, v)])
                cute.autovec_copy(x[(None, v)], xf)
                wf = cute.make_fragment_like(w[(None, v)])
                cute.autovec_copy(w[(None, v)], wf)
                # Qwen3_5RMSNorm scales by (1 + weight), wholly in fp32, with a
                # single bf16 cast at the end: these weights are zero-centred
                # offsets, not factors, and an intermediate round would change
                # the value. See the HF RMSNorm implementation.
                normed = xf.load().to(Float32) * rstd
                y = cute.make_fragment_like(xf)
                y.store((normed * (Float32(1.0) + wf.load().to(Float32))).to(BFloat16))
                cute.autovec_copy(y, x[(None, v)])
        cute.arch.sync_warp()
        if lane == 0:
            ctx.finish_page(1, 1)   # this warp's norm-weight reads are complete
        cute.arch.barrier(barrier_id=CONSUMER_BARRIER,
                          number_of_threads=32 * self.cfg.consumer_warps)
        if warp == 0:
            mark(ctx, RMS_END)

    @cute.jit
    def matvec_consumer(self, ctx, model):
        """Warp w reads ring slot w % 4, quarter w // 4 of both of its rows."""
        op, warp, lane = ctx.opcode, ctx.warp, ctx.lane
        s = warp % RING_SLOTS
        quarter = warp // RING_SLOTS
        cute.arch.mbarrier_wait(ctx.sem(MV_INPUT), 0)
        if is_rms(op):
            self.rms_in_place(ctx)
        mark(ctx, CONSUMER_READY_BASE + warp)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(QUARTERS * MAX_TILE_ROWS))
        xg = cute.zipped_divide(ctx.page_tensor(0, BFloat16, cute.make_layout(ROW)), (VEC,))
        rows_total = ring_rows_of(op, 2 * BA_HEADS)
        if op == OP_LIN_IN:
            if ctx.inst(W_CHUNK) == 2:
                rows_total = Int32(2 * BA_HEADS)
        rounds = rows_total // RING_ROWS
        # This opcode's quarter, in 16 B vectors per lane. K varies by opcode, so
        # the lane count need not divide 32: down's quarter is 136 vectors, i.e.
        # four full lane-rounds plus eight lanes of a fifth.
        quarter_vecs = self.row_elements(ctx) // QUARTERS // VEC
        base = quarter * quarter_vecs
        for k in range(rounds):
            cute.arch.mbarrier_wait(ctx.sem(RING_FULL + s), k & 1)
            accs = []
            for i in cutlass.range_constexpr(ROWS_PER_SLOT):
                wg = cute.zipped_divide(
                    ctx.page_tensor(2 + ROWS_PER_SLOT * s + i, BFloat16,
                                    cute.make_layout(ROW)), (VEC,))
                acc = Float32(0.0)
                for j in cutlass.range_constexpr(MAX_QUARTER_VECS):
                    if lane + 32 * j < quarter_vecs:
                        src = wg[(None, base + lane + 32 * j)]
                        f = cute.make_fragment_like(src)
                        cute.autovec_copy(src, f)
                        xs = xg[(None, base + lane + 32 * j)]
                        xf = cute.make_fragment_like(xs)
                        cute.autovec_copy(xs, xf)
                        p = f.load().to(Float32) * xf.load().to(Float32)
                        acc = acc + p.reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
                accs.append(acc)
            cute.arch.sync_warp()
            if lane == 0:
                if k + 1 < rounds:
                    cute.arch.mbarrier_arrive(ctx.sem(RING_EMPTY))
                else:
                    for i in cutlass.range_constexpr(ROWS_PER_SLOT):
                        ctx.finish_page(2 + ROWS_PER_SLOT * s + i,
                                        self.cfg.consumer_warps // QUARTERS)
            for i in cutlass.range_constexpr(ROWS_PER_SLOT):
                total = cute.arch.warp_reduction_sum(accs[i])
                if lane == 0:
                    row = k * RING_ROWS + ROWS_PER_SLOT * s + i
                    out[row * QUARTERS + quarter] = total
        cute.arch.sync_warp()
        mark(ctx, CONSUMER_MATH_END_BASE + warp)
        if lane == 0:
            ctx.finish_page(0, 1)
            cute.arch.mbarrier_arrive(ctx.sem(MV_DONE))

    @cute.jit
    def row_sum(self, out, row):
        """Sum the four warp quarters of one output row, in warp order."""
        value = Float32(0.0)
        for q in cutlass.range_constexpr(QUARTERS):
            value = value + out[row * QUARTERS + q]
        return value

    @cute.jit
    def matvec_storer(self, ctx, model):
        """Epilogue with one output row per lane; publish exactly this tile."""
        d = self.dims
        op, lane, block, layer = ctx.opcode, ctx.lane, ctx.inst(W_START), ctx.inst(W_LAYER)
        for lid in cutlass.range_constexpr(SPARE_FIRST, NUM_PAGES):
            page_wait(ctx, lid, STORER)
            page_release(ctx, lid, STORER)
        if not is_rms(op):
            page_wait(ctx, 1, STORER)
            page_release(ctx, 1, STORER)
        cute.arch.mbarrier_wait(ctx.sem(MV_INPUT), 0)
        cute.arch.mbarrier_wait(ctx.sem(MV_DONE), 0)
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(QUARTERS * MAX_TILE_ROWS))
        residual = cute.make_tensor(self.residual_ptr(ctx),
                                    cute.make_layout(OUT_ROWS[OP_OPROJ]))
        rows = OUT_ROWS[OP_QKV]
        if op == OP_LIN_IN and ctx.inst(W_CHUNK) == 2:
            # 2 * value_heads rows: [b for every head, then a for every head],
            # HF Linear returns BF16 before sigmoid/softplus; retain that
            # rounding even though this intermediate buffer uses FP32.
            heads = BA_HEADS
            for i in cutlass.range_constexpr((2 * heads + 31) // 32):
                r = lane + 32 * i
                if r < 2 * heads:
                    value = _bf(self.row_sum(out, r))
                    if r < heads:
                        model.lin_ba[(0, block * heads + r)] = value
                    else:
                        model.lin_ba[(1, block * heads + r - heads)] = value
        elif op == OP_LMHEAD:
            model.logits[block * OUT_ROWS[OP_LMHEAD] + lane] = self.row_sum(out, lane)
        elif op == OP_UPGATE:
            if lane < rows:
                g = _bf(self.row_sum(out, lane))
                u = _bf(self.row_sum(out, rows + lane))
                silu = _bf(g / (Float32(1.0) + cute.math.exp(-g)))
                model.silu_out[block * rows + lane] = (silu * u).to(BFloat16)
        elif lane < rows:
            y = self.row_sum(out, lane)
            row = block * rows + lane
            if op == OP_QKV:
                model.qkv_out[row] = y.to(BFloat16)
            elif op == OP_LIN_IN:
                if ctx.inst(W_CHUNK) == 0:
                    # This producer owns the projected channel and its causal window.
                    slot = self.linear_slot(layer)
                    current = _bf(y)
                    acc = Float32(0.0)
                    for tap in cutlass.range_constexpr(d.conv_kernel):
                        value = current
                        if cutlass.const_expr(tap + 1 < d.conv_kernel):
                            value = model.conv_state[(slot, row, tap + 1)].to(Float32)
                        model.conv_state[(slot, row, tap)] = value.to(BFloat16)
                        acc = acc + value * model.w_conv[(slot, row, 0, tap)].to(Float32)
                    x = _bf(acc)
                    model.lin_conv_out[row] = (x / (Float32(1.0) + cute.math.exp(-x))).to(BFloat16)
                elif ctx.inst(W_CHUNK) == 1:
                    model.lin_z[row] = y.to(BFloat16)
            elif op == OP_OPROJ or op == OP_LIN_OUT:
                model.mix_part[(ctx.inst(W_CHUNK), row)] = y
            else:
                model.down_part[(ctx.inst(W_CHUNK), row)] = y
        cute.arch.sync_warp()
        # Three opcodes reduce FP32 partials across contraction chunks: Down over
        # the intermediate, O and out_proj over their 4096-wide inputs, which do
        # not fit one page. The last arriving chunk sums in chunk order and adds
        # the residual once.
        if op == OP_DOWN or op == OP_OPROJ or op == OP_LIN_OUT:
            last = Int32(0)
            if lane == 0:
                last = arrive_last(model.bar, ctx.inst(W_RED_BASE) + block, ctx.inst(W_N_CHUNKS))
            last = cute.arch.shuffle_sync(last, 0)
            cute.arch.sync_warp()
            if last == 1:
                if lane < rows:
                    row = block * rows + lane
                    acc = Float32(0.0)
                    if op == OP_DOWN:
                        parts = []
                        for chunk in cutlass.range_constexpr(d.n_down_chunks):
                            parts.append(model.down_part[(chunk, row)])
                        for chunk in cutlass.range_constexpr(d.n_down_chunks):
                            acc = acc + parts[chunk]
                    else:
                        mixed = []
                        for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                            mixed.append(model.mix_part[(chunk, row)])
                        for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                            acc = acc + mixed[chunk]
                    model.hidden[row] = (residual[lane].to(Float32) + _bf(acc)).to(BFloat16)
                cute.arch.sync_warp()
                if lane == 0:
                    signal_tile(ctx, model.bar, block)
                mark(ctx, SIGNAL)
        elif op != OP_LMHEAD:
            if lane == 0:
                signal_tile(ctx, model.bar, block)
            mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
