"""Nominal per-task GMEM payload bytes of the Qwen3-8B batch8 instruction ABI.

Weights are read once per tile and shared by the eight requests; activations,
history KV and outputs scale with the requests. These byte counts seed the
critical-path scheduler. They are not cache misses or a fitted runtime model.
"""
from .instructions import (
    BATCH, K_TILE, PARTITIONS, ATTN_QUERY_GROUPS, ROWS, QKV_ROWS, UPGATE_ROWS, MATVEC_OPS,
    OP_ATTN, OP_DOWN, OP_LMHEAD, OP_NORMST, OP_OPROJ, OP_QKV, OP_UPGATE,
    W_START, W_N_CHUNKS, W_PARTITION, W_QUERY_GROUP, partial_stride,
)

BF16, F32, INSTRUCTION_BYTES = 2, 4, 128


def task_bytes(task, dims, context):
    """Bytes of one task when every request has `context` history tokens."""
    w, op = task.words, task.opcode
    if op in MATVEC_OPS:
        width = dims.inter if op == OP_DOWN else dims.q_dim if op == OP_OPROJ else dims.hidden
        rows = QKV_ROWS if op == OP_QKV else ROWS
        # Weight tiles and their eight activation rows. Gamma and normalization
        # outputs belong to the single normalization task at the residual site.
        total = (rows + BATCH) * width * BF16
        if op in (OP_OPROJ, OP_DOWN):
            total += BATCH * rows * BF16  # residual input
            total += BATCH * F32  # residual tile sums
        output_rows = UPGATE_ROWS if op == OP_UPGATE else rows
        output_size = F32 if op == OP_LMHEAD else BF16
        return total + BATCH * output_rows * output_size + INSTRUCTION_BYTES
    if op == OP_ATTN:
        D, G = dims.head_dim, dims.gqa
        part=w[W_PARTITION]
        blocks=(context+64)//64
        start=((blocks-1)*(PARTITIONS-part-1)//(PARTITIONS*2))*2
        end=blocks if part==0 else ((blocks-1)*(PARTITIONS-part)//(PARTITIONS*2))*2
        history=max(0,min(context,end*64)-start*64)
        total=(G+2)*D*BF16+4*D*BF16+history*2*D*BF16
        total+=partial_stride(dims)*F32*2+(G*D*BF16)/PARTITIONS
        if part==0:total+=2*D*BF16
        return total + INSTRUCTION_BYTES
    if op == OP_NORMST:
        # Nominal payload counts each input, gamma and normalized output once.
        total = (2 * BATCH + 1) * dims.hidden * BF16
        if w[W_START] != 0:
            total += BATCH * (dims.hidden // ROWS) * F32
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
