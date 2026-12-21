"""Nominal per-task GMEM payload for the Qwen3.5-4B instruction ABI.

No dependencies are inferred here; the supplied Graph is the sole DAG. Bytes
describe nominal reads/writes, not cache misses, MBU or fitted runtime.

The model is hybrid, so a task's payload depends on which layer kind it serves:
the 16 full-attention layers read a KV history that grows with context, while
the 48 linear-attention layers read a fixed-size recurrent state and conv
window. That is why the decode byte count barely moves with context here.
"""
from .instructions import (
    BA_HEADS, STATE_SHARDS, CONV_ROWS, LIN_OUT_CHUNKS, OPROJ_CHUNKS, OP_ATTN_MERGE, OP_ATTN_PARTIAL, OP_DOWN,
    OP_LIN_CONV, OP_LIN_IN, OP_LIN_OUT, OP_LIN_STATE, OP_LMHEAD, OP_OPROJ,
    OP_QKV, OP_UPGATE, OUT_ROWS, ROWS_PER_OUT, PARTITIONS, W_CHUNK, W_LAYER,
    W_PARTITION, partial_stride,
)

B, F = 2, 4          # bf16 and fp32 bytes


def task_bytes(task, dims, context):
    """context is the history count (model.pos) before the current KV append."""
    w, op = task.words, task.opcode
    H = dims.hidden

    if op == OP_ATTN_MERGE:
        return PARTITIONS * (dims.head_dim + 3) * F + dims.head_dim * 2 * B

    if op == OP_ATTN_PARTIAL:
        partition = w[W_PARTITION]
        history = (context - 1 - partition) // PARTITIONS + 1 if context > partition else 0
        D, G = dims.head_dim, dims.gqa
        stride = partial_stride(dims)
        current = int(partition == context % PARTITIONS)
        # this token's q+gate+k+v, the norm/RoPE constants, the history rows,
        # the published partial, the appended KV row and the merged share.
        return ((2 * G + 2) * D * B + (2 * D + 2 * dims.rotary_dim) * B
                + history * D * 2 * B + stride * F
                + current * D * 2 * B)

    if op == OP_LIN_CONV:
        # conv taps and window for its channels, the token's channels, outputs.
        return (CONV_ROWS * dims.conv_kernel * B * 2 + CONV_ROWS * B
                + CONV_ROWS * B + CONV_ROWS * dims.conv_kernel * B)

    if op == OP_LIN_STATE:
        hk, hv = dims.linear_key_head_dim, dims.linear_value_head_dim
        # the fp32 state read and written, this head's q/k/v slices, its gate
        # column and the published output column.
        width = hv // STATE_SHARDS
        # Each shard reads this head's Q/K/V and owns width state columns.
        # Include partial output write/read plus the final gate and gated output.
        return 2 * hk * width * F + (2 * hk + hv) * B + 4 * width * B

    # Matvec family: weight rows of this opcode's contraction width, the
    # matching slice of the input, and the tile's output. K is not `hidden` for
    # every opcode: O and out_proj contract over 6144 and Down over the
    # intermediate, so all three read one chunk per task (see instructions.py).
    rows = OUT_ROWS[op] * ROWS_PER_OUT[op]
    if op == OP_LIN_IN and w[W_CHUNK] == 2:
        rows = 2 * BA_HEADS
    k = H
    if op == OP_OPROJ:
        k = dims.q_dim // OPROJ_CHUNKS
    elif op == OP_LIN_OUT:
        k = dims.linear_value_dim // LIN_OUT_CHUNKS
    elif op == OP_DOWN:
        k = dims.down_chunk
    total = rows * k * B + k * B
    if op in (OP_QKV, OP_UPGATE, OP_LMHEAD, OP_LIN_IN):
        total += H * B                       # the RMSNorm weight vector
    if op in (OP_OPROJ, OP_DOWN, OP_LIN_OUT):
        total += OUT_ROWS[op] * B            # the residual rows
    if op == OP_DOWN:
        total += OUT_ROWS[op] * (F + F + B / dims.n_down_chunks)
    elif op in (OP_OPROJ, OP_LIN_OUT):
        # one FP32 partial written, and all of them read by the last arriver
        chunks = OPROJ_CHUNKS if op == OP_OPROJ else LIN_OUT_CHUNKS
        total += OUT_ROWS[op] * (F + F / chunks)
    elif op == OP_LMHEAD:
        total += OUT_ROWS[op] * F
    elif op == OP_LIN_IN and w[W_CHUNK] == 2:
        total += 2 * BA_HEADS * F
    else:
        total += OUT_ROWS[op] * B
    if op == OP_LIN_IN and w[W_CHUNK] == 0:
        # Each row reads the previous three taps and four weights, then writes four state entries.
        total += rows * (3 * dims.conv_kernel - 1) * B
    return total


def task_costs(graph, dims, contexts=(16, 128, 1024, 8192), mode='mean_bytes'):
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
    """Repository MBU components: projection/LM weights, history KV, embedding.

    `state_bytes` separately records one copy of conv/recurrent state; the
    published logical MBU excludes its read/write traffic, as documented.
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


def byte_counts(graph, context):
    from agent.paths import ROOT
    from megakernel_models.qwen3_5_4b.config import QwenDims
    dims = QwenDims.from_json(ROOT / 'megakernel_models/qwen3_5_4b/hf_config.json')
    return [task_bytes(task, dims, context) for task in graph.tasks]
