"""Nominal per-task GMEM payload bytes of the Llama-3.2-1B batch8 instruction ABI.

Weights are read once per tile and shared by the eight requests; activations,
history KV and outputs scale with the requests. These byte counts seed the
critical-path scheduler. They are not cache misses or a fitted runtime model.
"""
from .instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, UPGATE_ROWS, MATVEC_OPS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_NORMST, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_N_CHUNKS, W_PARTITION, partial_stride,
)

BF16, F32, INSTRUCTION_BYTES = 2, 4, 128


def task_bytes(task, dims, context):
    """Bytes of one task when every request has `context` history tokens."""
    w, op = task.words, task.opcode
    if op in MATVEC_OPS:
        n = w[W_N_CHUNKS]
        total = ROWS * K_TILE * BF16 + BATCH * K_TILE * BF16
        if op in (OP_QKV, OP_UPGATE, OP_LMHEAD):
            total += K_TILE * BF16 + (dims.hidden // ROWS) * BATCH * F32   # norm slice, stats
        if op in (OP_OPROJ, OP_DOWN):
            total += BATCH * ROWS * BF16                                      # residual rows
        outputs = BATCH * ROWS
        total += outputs * F32                                                # chunk partial
        # Last-arriver reduction, amortised over the tile's chunks. QKV has none:
        # attention reads the chunk partials directly.
        if op != OP_QKV:
            out_bytes = {OP_OPROJ: BF16, OP_DOWN: BF16, OP_LMHEAD: F32, OP_UPGATE: BF16 / 2}[op]
            total += (outputs * n * F32 + outputs * out_bytes) / n
        return total + INSTRUCTION_BYTES
    if op == OP_ATTN:
        D, G = dims.head_dim, dims.gqa
        part = w[W_PARTITION]
        lo, hi = part * context // PARTITIONS, (part + 1) * context // PARTITIONS
        stride = partial_stride(dims)
        total = 2 * (G + 2) * D * F32 + 2 * D * BF16 + (hi - lo) * 2 * D * BF16 + stride * F32
        total += (2 * D * BF16 if part == PARTITIONS - 1 else 0)
        total += (PARTITIONS * stride * F32 + G * D * BF16) / PARTITIONS   # last-arriver merge
        return total + INSTRUCTION_BYTES
    if op == OP_NORMST:
        return BATCH * dims.hidden * BF16 + (dims.hidden // ROWS) * BATCH * F32 + INSTRUCTION_BYTES
    raise ValueError(f'unsupported opcode {op}')


def task_costs(graph, dims, contexts=(16, 128, 1024, 8192), mode='mean_fraction'):
    """One context-aggregated work vector for one common plan (same rule as batch1)."""
    if not contexts:
        raise ValueError('at least one context is required')
    values = [[task_bytes(t, dims, int(c)) for t in graph.tasks] for c in contexts]
    if mode == 'mean_bytes':
        return [sum(v[i] for v in values) / len(values) for i in range(len(graph))]
    if mode != 'mean_fraction':
        raise ValueError('cost aggregation must be mean_bytes or mean_fraction')
    totals = [sum(v) for v in values]
    scale = sum(totals) / len(totals)
    return [sum(v[i] / total for v, total in zip(values, totals)) / len(values) * scale
            for i in range(len(graph))]
