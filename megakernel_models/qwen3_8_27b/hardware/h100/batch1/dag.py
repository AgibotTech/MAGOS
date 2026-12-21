"""Qwen3.8-27B decode tasks and exact counter dependencies; independent of workers.

One fixed tile policy serves every context. A layer emits either the
full-attention or the linear-attention task group, then the shared MLP. The
full-attention output is published by the last arriving partition; the DAG
records all contributors.

The gated delta rule is sequential **in tokens**, not in heads: at decode there
is one token, so a layer's 48 value heads are 48 independent state tasks whose
only shared input is the conv output. The recurrent state itself carries across
decode steps through GMEM, which is a loop-carried dependency of the step, not
an edge inside one step's DAG.
"""
from . import page_layout as pages
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    BATCH, DOWN_K, DOWN_CHUNKS, BA_ROWS, BA_BLOCKS, CounterLayout, RmsQkvGate, OProjResidual, RmsUpGateSilu,
    DownProjResidual, RmsLmHead, RmsLinearIn, LinearState,
    LinearOutResidual, AttnPartial,
    OUT_ROWS, OP_UPGATE, OP_LMHEAD, OP_LIN_IN, OPROJ_CHUNKS, LINEAR_OUTPUT_GROUPS, PARTITIONS, W_FINAL_SIGNAL,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    tasks, outputs = [], []
    layout.ordinary_publications = {}
    previous = ()  # the embedding row is staged before launch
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
        for chunk in range(DOWN_CHUNKS):
            for block in range(layout.down_blocks):
                tasks.append(DownProjResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=DOWN_CHUNKS, waits=(Wait(upgate + chunk, min(DOWN_K, dims.inter-chunk*DOWN_K)//OUT_ROWS[OP_UPGATE]),),
                    signal=Signal(down, layout.down_blocks)))
        return (Wait(down, layout.down_blocks),)

    def output_projection(op, layer, blocks, reduction, ready, arrivals, done):
        # Give the first rows a short dependency chain while other heads finish.
        # On the remaining rows a longer contraction amortizes loads and arrivals.
        regions = pages.ATTENTION_OUTPUT_REGIONS
        head_groups = 4
        if op is LinearOutResidual:
            regions = pages.LINEAR_OUTPUT_REGIONS
            head_groups = LINEAR_OUTPUT_GROUPS
        assert regions[-1][2] == blocks
        for splits, first_block, end_block in regions:
            groups = head_groups // splits
            for chunk in range(splits):
                waits = (Wait(ready + chunk * groups, arrivals, count=groups),)
                for block in range(first_block, end_block):
                    tasks.append(op(layer=layer, start=block, chunk=chunk, n_chunks=splits,
                                    reduce_base=reduction if splits > 1 else 0,
                                    waits=waits, signal=Signal(done, blocks)))
        return (Wait(done, blocks),)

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
        # Each request has its own history, so the partitions split by request:
        # BATCH x kv_heads x PARTITIONS tasks, and every request's merge reads
        # only its own partials.
        for request in range(BATCH):
            for head in range(dims.kv_heads):
                needs = (Wait(qkv + head * dims.gqa * 2, layout.blocks_per_head,
                              count=dims.gqa * 2),
                         Wait(qkv + q_groups + head, layout.blocks_per_head),
                         Wait(qkv + q_groups + dims.kv_heads + head, layout.blocks_per_head))
                arrival = (layout.base(layer, 'attn_partial')
                           + request * dims.kv_heads + head)
                heads_per_chunk = dims.kv_heads // OPROJ_CHUNKS
                publication = (attention + (head // heads_per_chunk) * BATCH * heads_per_chunk
                               + request * heads_per_chunk + head % heads_per_chunk)
                contributors = tuple(range(len(tasks), len(tasks) + PARTITIONS))
                for partition in range(PARTITIONS):
                    tasks.append(AttnPartial(layer=layer, kv_head=head, partition=partition,
                                             request=request, waits=needs, signal=Signal(arrival),
                                             final_signal=publication))
                outputs.append(CollectiveOutput(contributors, arrival, PARTITIONS, publication,
                                                1, 'last_arriver', W_FINAL_SIGNAL))
        oproj = layout.base(layer, 'oproj')
        reduction = layout.base(layer, 'oproj_reduce')
        return output_projection(OProjResidual, layer, layout.o_blocks, reduction,
                                 attention, 1, oproj)

    def linear_attention(layer):
        ready = layout.base(layer, 'lin_ready')
        lin_state = layout.base(layer, 'lin_state')
        lin_out = layout.base(layer, 'lin_out')
        rows = OUT_ROWS[OP_LIN_IN]
        key_tiles = dims.linear_key_head_dim // rows
        value_tiles = dims.linear_value_head_dim // rows
        arrivals = 2 * key_tiles + 2 * value_tiles + 2
        heads_per_chunk = dims.linear_value_heads // LINEAR_OUTPUT_GROUPS

        def projection(block, chunk, first_head, count):
            first = ready + first_head
            layout.ordinary_publications[len(tasks)] = tuple(range(first, first+count))
            tasks.append(RmsLinearIn(layer=layer, start=block, chunk=chunk,
                                     waits=previous, signal=Signal(first)))

        # B/A tiles publish independent head counters after their stores.
        for block in range(BA_BLOCKS):
            projection(block, 2, (block*BA_ROWS) % dims.linear_value_heads, BA_ROWS)
        # Expose each group's complete inputs before emitting its state tasks.
        for key_head in range(dims.linear_key_heads):
            first_head = key_head*dims.linear_gqa
            for part in range(2):
                for tile in range(key_tiles):
                    block = (part*dims.linear_key_dim + key_head*dims.linear_key_head_dim)//rows + tile
                    projection(block, 0, first_head, dims.linear_gqa)
            for head in range(first_head, first_head+dims.linear_gqa):
                for tile in range(value_tiles):
                    projection((2*dims.linear_key_dim+head*dims.linear_value_head_dim)//rows+tile,
                               0, head, 1)
                    projection(head*value_tiles+tile, 1, head, 1)
            for request in range(BATCH):
                for head in range(first_head, first_head+dims.linear_gqa):
                    group_counter = lin_state + (head // heads_per_chunk) * BATCH + request
                    tasks.append(LinearState(layer=layer, head=head, request=request,
                        publish=group_counter,
                        waits=(Wait(ready+head, arrivals),),
                        signal=Signal(group_counter, dims.linear_value_heads)))
        reduction = layout.base(layer, 'lin_out_reduce')
        return output_projection(LinearOutResidual, layer, layout.out_blocks, reduction,
                                 lin_state, heads_per_chunk, lin_out)

    # The first projection on each worker acquires the entire residual row.
    # Every subsequent residual writer needs all input groups, so that row
    # stays live until every reader of the boundary has consumed it.
    for layer in range(dims.layers):
        mix_done = full_attention(layer) if layer in full else linear_attention(layer)
        previous = mlp(layer, mix_done)
    for block in range(dims.vocab // OUT_ROWS[OP_LMHEAD]):
        tasks.append(RmsLmHead(layer=dims.layers, start=block, waits=previous))
    return tasks, outputs, layout


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs, layout = build_workload(dims)
    return build_collective_graph(tasks, outputs, layout.ordinary_publications)
