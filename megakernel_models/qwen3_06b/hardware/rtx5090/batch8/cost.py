"""Nominal per-task GMEM payload bytes of the batch8 instruction ABI.

Weights are read once per tile and shared by the eight requests; activations,
history KV and outputs scale with the requests. These byte counts seed the
critical-path scheduler. They are not cache misses or a fitted runtime model.
"""
from .instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, UPGATE_ROWS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_CHUNK, W_KV_HEAD, W_LAYER, W_N_CHUNKS, W_PARTITION, W_REQUEST, partial_stride,
)

BF16, F32, INSTRUCTION_BYTES = 2, 4, 128


def task_bytes(task, dims, context):
    """Bytes of one task when every request has `context` history tokens."""
    w, op = task.words, task.opcode
    if op in (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD):
        rows = ROWS
        total = rows * K_TILE * BF16 + BATCH * K_TILE * BF16
        if op in (OP_QKV, OP_UPGATE, OP_LMHEAD):
            total += K_TILE * BF16                                   # norm weights
        if op in (OP_OPROJ, OP_DOWN):
            n = w[W_N_CHUNKS]
            total += BATCH * rows * (BF16 + F32)                     # residual, partial
            total += BATCH * rows * (n * F32 + BF16) / n             # last-arriver reduction
        elif op == OP_UPGATE:
            total += BATCH * UPGATE_ROWS * BF16
        else:
            total += BATCH * rows * (F32 if op == OP_LMHEAD else BF16)
        return total + INSTRUCTION_BYTES
    if op == OP_ATTN:
        D, G = dims.head_dim, dims.gqa
        part = w[W_PARTITION]
        lo, hi = part * context // PARTITIONS, (part + 1) * context // PARTITIONS
        stride = partial_stride(dims)
        total = (G + 2) * D * BF16 + 4 * D * BF16 + (hi - lo) * 2 * D * BF16 + stride * F32
        total += (2 * D * BF16 if part == PARTITIONS - 1 else 0)
        total += (PARTITIONS * stride * F32 + G * D * BF16) / PARTITIONS   # last-arriver merge
        return total + INSTRUCTION_BYTES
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
