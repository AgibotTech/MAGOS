"""Batch8 Qwen3-4B decode tasks and exact counter dependencies; independent of workers.

One fixed tile/partition policy serves every context. Attention final
publication belongs to the last arriving partition of each (kv_head, request);
the DAG includes all contributors.

There is no split-K here: a matvec instruction reduces its whole K, so the only
collective output left is attention's. What is new instead is RMSNorm, eight
single-tile tasks per (layer, norm) that all publish tile 0 of one counter, so
the dependent matvecs wait for a target of BATCH.

The chain of a layer is
  rms_attn -> qkv -> attention -> o_proj -> rms_mlp -> upgate -> down
and it also orders every buffer reuse. `normed` is overwritten by rms_mlp only
after o_proj completed, and o_proj runs behind attention, which runs behind the
qkv tasks that read the previous contents; `hidden` is overwritten by o_proj
only after rms_attn of the same layer has read it. No WAR edge therefore needs
a counter of its own.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    BATCH, PARTITIONS, ROWS, UPGATE_ROWS, W_FINAL_SIGNAL, CounterLayout,
    AttnPartial, DownProj, LmHead, OProj, Qkv, RmsNormRow, UpGateSilu,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    full_tiles = dims.hidden // ROWS
    tail = full_tiles % 114
    split = 2*114-full_tiles
    spans = [(r, ROWS) for r in range(0, (full_tiles - split) * ROWS, ROWS)]
    spans.extend((r, ROWS // 2) for r in range((full_tiles - split) * ROWS, dims.hidden, ROWS // 2))
    tasks, outputs = [], []
    previous = ()  # initial embeddings are ready before kernel launch
    for layer in range(dims.layers):
        rms_attn = layout.base(layer, 'rms_attn')
        row = layout.norm_row(layer, 'attn')
        for request in range(BATCH):
            tasks.append(RmsNormRow(layer=layer, request=request, norm_row=row,
                                    waits=previous, signal=Signal(rms_attn)))
        qkv = layout.base(layer, 'qkv_head')
        normed = (Wait(rms_attn, BATCH),)
        for tile in range(dims.qkv_dim // ROWS):
            tasks.append(Qkv(layer=layer, start=tile, end=tile + 1,
                             n_chunks=layout.hidden_chunks, waits=normed,
                             signal=Signal(qkv, layout.tiles_per_head)))
        attention = layout.base(layer, 'attn')
        for head in range(dims.kv_heads):
            needs = (Wait(qkv + head * dims.gqa, layout.tiles_per_head, count=dims.gqa),
                     Wait(qkv + dims.heads + head, layout.tiles_per_head),
                     Wait(qkv + dims.heads + dims.kv_heads + head, layout.tiles_per_head))
            for request in range(BATCH):
                assert PARTITIONS == 1
                tasks.append(AttnPartial(layer=layer,kv_head=head,request=request,
                                         partition=0,final_signal=attention+head,
                                         waits=needs,signal=Signal(attention+head)))
        # An O tile reduces the whole q_dim, so it needs every head published.
        oproj = layout.base(layer, 'oproj')
        for tile in range(layout.hidden_tiles):
            tasks.append(OProj(layer=layer, start=tile, end=tile + 1,
                               n_chunks=layout.o_chunks,
                               waits=(Wait(attention,BATCH,count=dims.kv_heads),),
                               signal=Signal(oproj, layout.hidden_tiles)))
        rms_mlp = layout.base(layer, 'rms_mlp')
        row = layout.norm_row(layer, 'mlp')
        for request in range(BATCH):
            tasks.append(RmsNormRow(layer=layer, request=request, norm_row=row,
                                    waits=(Wait(oproj, layout.hidden_tiles),),
                                    signal=Signal(rms_mlp)))
        upgate = layout.base(layer, 'upgate')
        for tile in range(layout.upgate_tiles):
            tasks.append(UpGateSilu(layer=layer, start=tile, end=tile + 1,
                                    n_chunks=layout.hidden_chunks,
                                    waits=(Wait(rms_mlp, BATCH),),
                                    signal=Signal(upgate, 64)))
        down = layout.base(layer, 'down')
        for tile, (row, count) in enumerate(spans):
            tasks.append(DownProj(layer=layer, start=tile, end=tile + 1, row_start=row, row_count=count,
                                  n_chunks=layout.down_chunks,
                                  waits=(Wait(upgate,64,count=layout.down_chunks),),
                                  signal=Signal(down, len(spans))))
        previous = (Wait(down, len(spans)),)
    final = layout.base(dims.layers, 'rms_final')
    row = layout.norm_row(0, 'final')
    for request in range(BATCH):
        tasks.append(RmsNormRow(layer=dims.layers, request=request, norm_row=row,
                                waits=previous, signal=Signal(final)))
    for tile in range(layout.lm_tiles):
        tasks.append(LmHead(layer=dims.layers, start=tile, end=tile + 1,
                            n_chunks=layout.hidden_chunks, waits=(Wait(final, BATCH),)))
    return tasks, outputs


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs = build_workload(dims)
    return build_collective_graph(tasks, outputs)
