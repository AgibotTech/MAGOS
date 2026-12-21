"""Qwen3.5-4B executable tasks and complete counter dependencies.

The graph includes every contributor to last-arriver reductions. Linear-state
tasks wait for convolution, beta/decay and gate projections. Token-to-token
state dependencies are handled by sequential kernel launches.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    BA_HEADS, STATE_SHARDS, CONV_ROWS, CounterLayout, RmsQkvGate, OProjResidual, RmsUpGateSilu, DownProjResidual,
    RmsLmHead, RmsLinearIn, LinearConv, LinearState, LinearOutResidual, AttnPartial,
    OUT_ROWS, OP_QKV, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT,
    AttentionMerge, OPROJ_CHUNKS, LIN_OUT_CHUNKS, PARTITIONS, W_FINAL_SIGNAL,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    tasks, outputs = [], []
    previous = ()  # the embedding row is staged before launch
    qkv_rows = OUT_ROWS[OP_QKV]
    full = set(dims.full_layers)

    def mlp(layer, mix_done):
        """Shared SwiGLU MLP; `mix_done` is the wait on the layer's mixing output."""
        upgate = layout.base(layer, 'upgate_chunk')
        per_chunk = layout.upgate_blocks_per_chunk
        for block in range(dims.inter // OUT_ROWS[OP_UPGATE]):
            tasks.append(RmsUpGateSilu(layer=layer, start=block, waits=mix_done,
                                       signal=Signal(upgate, per_chunk)))
        down = layout.base(layer, 'down')
        reduction = layout.base(layer, 'down_reduce')
        for chunk in range(dims.n_down_chunks):
            for block in range(layout.down_blocks):
                tasks.append(DownProjResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=dims.n_down_chunks, waits=(Wait(upgate + chunk, per_chunk),),
                    signal=Signal(down, layout.down_blocks)))
        return (Wait(down, layout.down_blocks),)

    def full_attention(layer):
        qkv = layout.base(layer, 'qkv_head')
        attention = layout.base(layer, 'attn')
        # Row order (q+gate heads, k heads, v heads) follows the fused qkv_out.
        for block in range(layout.qkv_blocks):
            tasks.append(RmsQkvGate(layer=layer, start=block, waits=previous,
                                    signal=Signal(qkv, layout.blocks_per_head)))
        # A KV head's partitions need its own query heads with their gates, plus
        # that head's K and V. q_proj lays out 2 head-sized groups (query, gate)
        # per query head, so KV head h owns groups [2*h*gqa, 2*(h+1)*gqa).
        q_groups = 2 * dims.heads
        for head in range(dims.kv_heads):
            needs = (Wait(qkv + head * dims.gqa * 2, layout.blocks_per_head,
                          count=dims.gqa * 2),
                     Wait(qkv + q_groups + head, layout.blocks_per_head),
                     Wait(qkv + q_groups + dims.kv_heads + head, layout.blocks_per_head))
            arrival = layout.base(layer, 'attn_partial') + head
            for partition in range(PARTITIONS):
                tasks.append(AttnPartial(layer=layer, kv_head=head, partition=partition,
                                         waits=needs, signal=Signal(arrival),
                                         final_signal=attention))
        for head in range(dims.kv_heads):
            arrival = layout.base(layer, 'attn_partial') + head
            for query in range(dims.gqa):
                tasks.append(AttentionMerge(layer=layer, kv_head=head, query=query,
                                            waits=(Wait(arrival, PARTITIONS),), signal=Signal(attention)))
        oproj = layout.base(layer, 'oproj')
        reduction = layout.base(layer, 'oproj_reduce')
        # q_dim 6144 BF16 is 12 KB, wider than a 10 KB page, so O splits its
        # contraction and the last arriving chunk adds the residual once.
        for chunk in range(OPROJ_CHUNKS):
            for block in range(layout.o_blocks):
                tasks.append(OProjResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=OPROJ_CHUNKS, waits=(Wait(attention, dims.heads),),
                    signal=Signal(oproj, layout.o_blocks)))
        return (Wait(oproj, layout.o_blocks),)

    def linear_attention(layer):
        lin_z = layout.base(layer, 'lin_z')
        lin_ba = layout.base(layer, 'lin_ba')
        lin_conv = layout.base(layer, 'lin_conv')
        lin_state = layout.base(layer, 'lin_state')
        lin_out = layout.base(layer, 'lin_out')
        # chunk 0: the [q; k; v] conv input (plus the per-head b/a scalars on its
        # last tile). chunk 1: the gate z, which only the output stage reads.
        blocks_per_group = layout.lin_in_blocks // dims.linear_key_heads
        for block in range(layout.lin_in_blocks):
            channel = block * OUT_ROWS[OP_LIN_IN]
            if channel < 2 * dims.linear_key_dim:
                group = channel % dims.linear_key_dim // dims.linear_key_head_dim
            else:
                group = (channel - 2 * dims.linear_key_dim) // (dims.linear_gqa * dims.linear_value_head_dim)
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=0, waits=previous,
                                     signal=Signal(lin_conv + group, layout.lin_in_blocks)))
        gates_per_group = layout.lin_z_blocks // dims.linear_key_heads
        for block in range(layout.lin_z_blocks):
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=1, waits=previous,
                                     signal=Signal(lin_z, gates_per_group)))
        for tile in range(dims.linear_value_heads // BA_HEADS):
            tasks.append(RmsLinearIn(layer=layer, start=tile, chunk=2, waits=previous,
                                     signal=Signal(lin_ba, 1)))
        # One decode token: the heads are independent given the conv output.
        for head in range(dims.linear_value_heads):
            arrival = layout.base(layer, 'state_partial') + head
            ids = tuple(range(len(tasks), len(tasks) + STATE_SHARDS))
            for shard in range(STATE_SHARDS):
                tasks.append(LinearState(layer=layer, head=head, shard=shard, publish=lin_state,
                                         waits=(Wait(lin_conv + head // dims.linear_gqa, blocks_per_group), Wait(lin_ba + head // BA_HEADS, 1),
                                                Wait(lin_z + head // dims.linear_gqa, gates_per_group)),
                                         signal=Signal(arrival)))
            outputs.append(CollectiveOutput(ids, arrival, STATE_SHARDS, lin_state,
                                            1, 'last_arriver', W_FINAL_SIGNAL))
        reduction = layout.base(layer, 'lin_out_reduce')
        # value_dim 6144 BF16 does not fit a page either; same split as O.
        for chunk in range(LIN_OUT_CHUNKS):
            for block in range(layout.out_blocks):
                tasks.append(LinearOutResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=LIN_OUT_CHUNKS,
                    waits=(Wait(lin_state, dims.linear_value_heads),),
                    signal=Signal(lin_out, layout.out_blocks)))
        return (Wait(lin_out, layout.out_blocks),)

    for layer in range(dims.layers):
        mix_done = full_attention(layer) if layer in full else linear_attention(layer)
        previous = mlp(layer, mix_done)
    for block in range(dims.vocab // OUT_ROWS[OP_LMHEAD]):
        tasks.append(RmsLmHead(layer=dims.layers, start=block, waits=previous))
    return tasks, outputs, layout


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs, _ = build_workload(dims)
    return build_collective_graph(tasks, outputs)
