"""Nondependent-loader L2 hints for weight tiles DEPTH queue entries ahead.

Weights are immutable, so their DRAM traffic can run during the dependency
waits between a layer's phases. Before waiting for slot q, the nondependent
loader hints entry q + DEPTH (entry 0 primes [0, DEPTH]). A hint is not a
data-ready event: staging, dependency waits and page barriers are unchanged.
Based on batch1's measured two-entry prefetch, with batch8 tile geometry.
"""
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from Megatemplate import timing as tm
from Megatemplate.copy import bulk_prefetch_l2
from Megatemplate.runtime import MegakernelVM
from .....config import QwenDims
from ..instructions import (
    K_TILE, ROWS, UPGATE_ROWS, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_CHUNK, W_LAYER, W_START,
)

PREFETCH_ISSUE = tm.Field("weight_prefetch_issue", 124, count=2, level=tm.FINE)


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
        tile_bytes = ROWS * K_TILE * 2
        if op == OP_QKV:
            if lane == 0:
                bulk_prefetch_l2(model.w_qkv[(layer, tile * ROWS, None)].iterator, tile_bytes)
        elif op == OP_LMHEAD:
            if lane == 0:
                bulk_prefetch_l2(model.w_lm[(tile * ROWS, None)].iterator, tile_bytes)
        elif op == OP_UPGATE:
            if lane < 2:
                row = lane * d.inter + tile * UPGATE_ROWS
                bulk_prefetch_l2(model.w_gu[(layer, row, None)].iterator, tile_bytes // 2)
        elif op == OP_OPROJ:
            # One K chunk of 16 rows: strided 2 KiB segments, one per lane.
            if lane < ROWS:
                bulk_prefetch_l2(model.w_o[(layer, tile * ROWS + lane, None)].iterator + chunk * K_TILE,
                                 K_TILE * 2)
        elif op == OP_DOWN:
            if lane < ROWS:
                bulk_prefetch_l2(model.w_down[(layer, tile * ROWS + lane, None)].iterator + chunk * K_TILE,
                                 K_TILE * 2)


@dataclass(frozen=True, eq=False)
class PrefetchVM(MegakernelVM):
    pf: WeightPrefetch = None
    depth: int = 2

    @cute.jit
    def prefetch_window(self, vm, model, shared, worker, q, n, lane):
        if cutlass.const_expr(self.depth > 0):
            if lane == 0:
                self._record(vm, shared, worker, q, PREFETCH_ISSUE)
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
