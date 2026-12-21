"""Qwen3.5-4B executable tasks and complete counter dependencies.

The graph includes every contributor to last-arriver reductions. Linear-state
tasks wait for convolution, beta/decay and gate projections. Token-to-token
state dependencies are handled by sequential kernel launches.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    STATE_SPLITS, CONV_ROWS, CounterLayout, RmsQkvGate, OProjResidual, RmsUpGateSilu, DownProjResidual,
    RmsLmHead, RmsLinearIn, LinearConv, LinearState, LinearOutResidual, AttnPartial,
    OUT_ROWS, OP_QKV, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT,
    OPROJ_CHUNKS, LIN_OUT_CHUNKS, PARTITIONS, W_FINAL_SIGNAL,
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
        for chunk in range(dims.n_down_chunks):
            first = chunk * dims.down_chunk
            for tile in range(per_chunk):
                # Distribute the longer tasks across the two 170-worker waves.
                rows = 32 if (tile + 43 * (chunk // 2)) % per_chunk < 33 else 24
                block = chunk * per_chunk + tile
                tasks.append(RmsUpGateSilu(layer=layer, start=block, chunk=first,
                                           reduce_base=rows, waits=mix_done,
                                           signal=Signal(upgate, per_chunk)))
                first += rows
            assert first == (chunk + 1) * dims.down_chunk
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
            contributors = tuple(range(len(tasks), len(tasks) + PARTITIONS))
            for partition in range(PARTITIONS):
                tasks.append(AttnPartial(layer=layer, kv_head=head, partition=partition,
                                         waits=needs, signal=Signal(arrival),
                                         final_signal=attention))
            outputs.append(CollectiveOutput(contributors, arrival, PARTITIONS, attention,
                                            1, 'last_arriver', W_FINAL_SIGNAL))
        oproj = layout.base(layer, 'oproj')
        reduction = layout.base(layer, 'oproj_reduce')
        # The full input spans two pages. The last arriving O-projection chunk adds the residual once.
        for chunk in range(OPROJ_CHUNKS):
            for block in range(layout.o_blocks):
                tasks.append(OProjResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=OPROJ_CHUNKS, waits=(Wait(attention, dims.kv_heads),),
                    signal=Signal(oproj, layout.o_blocks)))
        return (Wait(oproj, layout.o_blocks),)

    def linear_attention(layer):
        lin_in = layout.base(layer, 'lin_in')
        lin_z = layout.base(layer, 'lin_z')
        lin_ba = layout.base(layer, 'lin_ba')
        lin_conv = layout.base(layer, 'lin_conv')
        lin_state = layout.base(layer, 'lin_state')
        lin_out = layout.base(layer, 'lin_out')
        input_tiles = CONV_ROWS // OUT_ROWS[OP_LIN_IN]
        z_tiles = dims.linear_value_head_dim // OUT_ROWS[OP_LIN_IN]
        key_tiles = dims.linear_key_head_dim // CONV_ROWS
        value_tiles = dims.linear_gqa * dims.linear_value_head_dim // CONV_ROWS
        conv_per_group = 2 * key_tiles + value_tiles
        # Chunk 0 projects the convolution inputs, chunk 1 the gates, and chunk 2 beta/decay.
        for block in range(layout.lin_in_blocks):
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=0, waits=previous,
                                     signal=Signal(lin_in, input_tiles)))
        for block in range(layout.lin_z_blocks):
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=1, waits=previous,
                                     signal=Signal(lin_z, z_tiles)))
        for block in range(layout.ba_blocks):
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=2, waits=previous,
                                     signal=Signal(lin_ba, layout.ba_blocks)))
        for block in range(layout.conv_blocks):
            key_region = dims.linear_key_dim // CONV_ROWS
            if block < 2 * key_region:
                group = (block % key_region) // key_tiles
            else:
                group = (block - 2 * key_region) // value_tiles
            tasks.append(LinearConv(layer=layer, start=block,
                                    waits=(Wait(lin_in + block, input_tiles),),
                                    signal=Signal(lin_conv + group, layout.conv_blocks)))
        for head in range(dims.linear_value_heads):
            arrival = layout.base(layer, 'state_arrival') + head
            contributors = tuple(range(len(tasks), len(tasks) + STATE_SPLITS))
            for stripe in range(STATE_SPLITS):
                tasks.append(LinearState(layer=layer, head=head, stripe=stripe, publish=lin_state,
                                         waits=(Wait(lin_conv + head // dims.linear_gqa, conv_per_group), Wait(lin_ba, layout.ba_blocks),
                                                Wait(lin_z + head, z_tiles)), signal=Signal(arrival)))
            outputs.append(CollectiveOutput(contributors, arrival, STATE_SPLITS, lin_state,
                                            1, 'last_arriver', W_FINAL_SIGNAL))
        reduction = layout.base(layer, 'lin_out_reduce')
        # The linear output projection uses the same two-chunk reduction as O.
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
