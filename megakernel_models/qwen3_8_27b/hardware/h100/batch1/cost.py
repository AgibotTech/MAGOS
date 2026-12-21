"""Nominal per-task GMEM payload for the Qwen3.8-27B instruction ABI.

No dependencies are inferred here; the supplied Graph is the sole DAG. Bytes
describe nominal reads/writes, not cache misses, MBU or fitted runtime.

The model is hybrid, so a task's payload depends on which layer kind it serves:
the 16 full-attention layers read a KV history that grows with context, while
the 48 linear-attention layers read a fixed-size recurrent state and conv
window. That is why the decode byte count barely moves with context here.
"""
from .instructions import (
    OP_NORM, BATCH, CONV_ROWS, DOWN_K, DOWN_CHUNKS, BA_ROWS, OP_ATTN_PARTIAL, OP_DOWN,
    OP_LIN_CONV, OP_LIN_IN, OP_LIN_OUT, OP_LIN_STATE, OP_LMHEAD, OP_OPROJ,
    OP_QKV, OP_UPGATE, OUT_ROWS, ROWS_PER_OUT, PARTITIONS, W_N_CHUNKS, W_CHUNK, W_PARTITION,
)

B, F = 2, 4          # bf16 and fp32 bytes


def task_bytes(task, dims, context):
    """Nominal bytes of one task with all BATCH requests decoded together.

    `context` is the history count (model.pos) before the current KV append.
    Matvec tasks stream their weight rows once and read/write one activation
    row per request, so the weight part does NOT scale with BATCH; the
    per-request opcodes (attention, conv, delta rule) are issued once per
    request and their cost is already per request.
    """
    w, op = task.words, task.opcode
    H = dims.hidden

    if op == OP_NORM:
        return 4 * H * B

    if op == OP_ATTN_PARTIAL:
        from ..flash_policy import split_count
        partition = w[W_PARTITION]
        blocks=(context+64)//64; splits=split_count(blocks); width=(blocks+splits-1)//splits
        first=splits*partition//PARTITIONS; last=splits*(partition+1)//PARTITIONS
        history=max(0,min(context,last*width*64)-min(context,first*width*64))
        D,G=dims.head_dim,dims.gqa
        # Unique owned FP32 writes; final combine reads/output amortized over
        # contributors because the last arriver is determined at runtime.
        partial=(last-first)*(G*D+G)*F
        combine=(splits*(G*D+G)*F+G*D*B)/PARTITIONS
        return ((2*G+2)*D*B+(2*D+2*dims.rotary_dim)*B
                +history*D*2*B+int(partition==0)*D*2*B+partial+combine)

    if op == OP_LIN_CONV:
        # conv taps and window for its channels, the token's channels, outputs.
        return (CONV_ROWS * dims.conv_kernel * B * 2 + CONV_ROWS * B
                + CONV_ROWS * B + CONV_ROWS * dims.conv_kernel * B)

    if op == OP_LIN_STATE:
        hk, hv = dims.linear_key_head_dim, dims.linear_value_head_dim
        # the fp32 state read and written, this head's q/k/v slices, its gate
        # column and the published output column.
        return (2 * hk * hv * F + (2 * hk + hv) * B + hv * B + hv * B)

    # Matvec family: weight rows of this opcode's contraction width once, the
    # matching slice of each request's input, and one output tile per request.
    # K is not `hidden` for every opcode: O and out_proj contract over 6144 and
    # Down over the intermediate, so all three read one chunk per task.
    rows = OUT_ROWS[op] * ROWS_PER_OUT[op]
    if op == OP_LIN_IN and w[W_CHUNK] == 2:
        rows = BA_ROWS
    k = H
    if op == OP_OPROJ:
        k = dims.q_dim // w[W_N_CHUNKS]
    elif op == OP_LIN_OUT:
        k = dims.linear_value_dim // w[W_N_CHUNKS]
    elif op == OP_DOWN:
        k = min(DOWN_K, dims.inter-w[W_CHUNK]*DOWN_K)
    # Cache reuse depends on the worker FIFO; seed with a cold normalized row.
    total = rows * k * B + BATCH * k * B
    if op in (OP_QKV, OP_UPGATE, OP_LIN_IN, OP_LMHEAD):
        total += H * B  # norm weight
    if op in (OP_OPROJ, OP_DOWN, OP_LIN_OUT):
        chunks = DOWN_CHUNKS if op == OP_DOWN else w[W_N_CHUNKS]
        total += BATCH * OUT_ROWS[op] * B / chunks  # residual read by the final arriver
    if op == OP_DOWN:
        total += BATCH * OUT_ROWS[op] * (F + F + B / DOWN_CHUNKS)
    elif op in (OP_OPROJ, OP_LIN_OUT):
        # Each partial is written and read once. The final BF16 store is shared.
        chunks = w[W_N_CHUNKS]
        total += BATCH * OUT_ROWS[op] * ((2 * F + B / chunks) if chunks > 1 else B)
    elif op == OP_LMHEAD:
        total += BATCH * OUT_ROWS[op] * F
    elif op == OP_LIN_IN and w[W_CHUNK] == 2:
        total += BATCH * BA_ROWS * F
    else:
        total += BATCH * OUT_ROWS[op] * B
    if op == OP_LIN_IN and w[W_CHUNK] == 0:
        total += rows * B * (3 * dims.conv_kernel + 1)
    return total


def task_costs(graph, dims, contexts=(16, 128, 1024, 8192), mode='mean_fraction'):
    """One context-aggregated work vector for one common plan (see 0.6B cost.py)."""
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


def useful_accounting(dims):
    """Useful bytes for MBU: projection and LM-head weights (norm vectors
    excluded), the full-attention KV history, the linear recurrent state and
    conv window, and one embedding row.

    Unlike the dense models, part of the per-step state does not scale with
    context: `state_bytes` is read and written every step regardless.
    """
    H = dims.hidden
    full = len(dims.full_layers)
    linear = len(dims.linear_layers)
    per_full = (dims.qkv_dim * H + H * dims.q_dim) * 2
    per_linear = ((dims.conv_dim + dims.linear_value_dim
                   + 2 * dims.linear_value_heads) * H + H * dims.linear_value_dim) * 2
    mlp = 3 * dims.inter * H * 2
    weights = full * per_full + linear * per_linear + dims.layers * mlp + dims.vocab * H * 2
    state = linear * (dims.state_elements * F + dims.conv_dim * dims.conv_kernel * B)
    return dict(weight_bytes=weights,
                kv_bytes_per_token=2 * full * dims.kv_dim * 2,
                state_bytes=state,
                embedding_bytes_per_request=H * 2)
