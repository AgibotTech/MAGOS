"""Nondependent-loader L2 hints for weight tiles DEPTH queue entries ahead.

Weights are immutable, so their DRAM traffic can run during the dependency
waits between a layer's phases. Before waiting for slot q, the nondependent
loader hints entry q + DEPTH (entry 0 primes [0, DEPTH]). A hint is not a
data-ready event: staging, dependency waits and page barriers are unchanged.
Based on batch1's measured two-entry prefetch, with batch8 tile geometry.

Ada has no `cp.async.bulk.prefetch.L2`, so every tile is covered by explicit
128B line hints spread across the warp instead of one bulk request per span.
"""
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from Megatemplate import timing as tm
from Megatemplate.copy import prefetch_l2
from Megatemplate.runtime import MegakernelVM
from .....config import QwenDims
from ..instructions import (
    K_TILE, ROWS, UPGATE_ROWS, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_CHUNK, W_LAYER, W_START,
)

PREFETCH_ISSUE = tm.Field("weight_prefetch_issue", 124, count=2, level=tm.FINE)


L2_LINE_HALVES = 64  # bf16 elements per 128B L2 line


@cute.jit
def hint_rows(base: cute.Pointer, n_rows, stride: cutlass.Constexpr,
              row_len: cutlass.Constexpr, lane):
    """WHOLE WARP: 128B L2 line hints over `n_rows` spans of `row_len` bf16.

    `stride == row_len` is the contiguous case, where the hints simply land
    adjacent; O and Down pass a K chunk of a longer row and so never hint the
    gaps. The work is spread over all 32 lanes rather than given to lane 0,
    because without the bulk request one lane would issue every line serially.
    """
    lines_per_row = row_len * 2 // 128
    for i in range(lane, n_rows * lines_per_row, 32):
        row = i // lines_per_row
        prefetch_l2(base + row * stride + (i - row * lines_per_row) * L2_LINE_HALVES)


@dataclass(frozen=True)
class WeightPrefetch:
    dims: QwenDims
    # Opcodes whose weights are hinted. QKV/O/LM tiles are already staged before
    # their dependencies are ready; UpGate/Down waves are DRAM-bound.
    opcodes: tuple = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD)

    @cute.jit
    def inst(self, instructions: cute.Tensor, model, worker, j, lane):
        """WHOLE WARP: hint the weight tile of queue entry j (no-op for other opcodes)."""
        d = self.dims
        op = instructions[worker, j, 0]
        if cutlass.const_expr(OP_QKV not in self.opcodes):
            if op == OP_QKV:
                op = Int32(0)
        if cutlass.const_expr(OP_OPROJ not in self.opcodes):
            if op == OP_OPROJ:
                op = Int32(0)
        if cutlass.const_expr(OP_LMHEAD not in self.opcodes):
            if op == OP_LMHEAD:
                op = Int32(0)
        layer = instructions[worker, j, W_LAYER]
        tile = instructions[worker, j, W_START]
        chunk = instructions[worker, j, W_CHUNK]
        if op == OP_QKV:
            # Rows are K_TILE long and K_TILE is `hidden`, so a ROWS-row tile
            # is one contiguous span; the hints just happen to be adjacent.
            hint_rows(model.w_qkv[(layer, tile * ROWS, None)].iterator,
                      ROWS, K_TILE, K_TILE, lane)
        elif op == OP_LMHEAD:
            hint_rows(model.w_lm[(tile * ROWS, None)].iterator,
                      ROWS, K_TILE, K_TILE, lane)
        elif op == OP_UPGATE:
            # Gate and up are UPGATE_ROWS apart in two halves of w_gu.
            for g in cutlass.range_constexpr(2):
                hint_rows(model.w_gu[(layer, g * d.inter + tile * UPGATE_ROWS, None)].iterator,
                          UPGATE_ROWS, K_TILE, K_TILE, lane)
        elif op == OP_OPROJ:
            # One K chunk of ROWS rows: strided K_TILE segments of a q_dim row.
            hint_rows(model.w_o[(layer, tile * ROWS, None)].iterator + chunk * K_TILE,
                      ROWS, d.q_dim, K_TILE, lane)
        elif op == OP_DOWN:
            hint_rows(model.w_down[(layer, tile * ROWS, None)].iterator + chunk * K_TILE,
                      ROWS, d.inter, K_TILE, lane)


@dataclass(frozen=True, eq=False)
class PrefetchVM(MegakernelVM):
    pf: WeightPrefetch = None
    depth: int = 2

    @cute.jit
    def prefetch_window(self, vm, model, shared, worker, q, n, lane):
        if cutlass.const_expr(self.depth > 0):
            if lane == 0:
                self._record(vm, shared, worker, q, PREFETCH_ISSUE, 0)
            first = Int32(q + self.depth)
            if q == 0:
                first = Int32(0)
            stop = Int32(q + self.depth + 1)
            if stop > n:
                stop = Int32(n)
            for j in range(first, stop):
                self.pf.inst(vm.instructions, model, worker, j, lane)
            if lane == 0:
                self._record(vm, shared, worker, q, PREFETCH_ISSUE, 1)
