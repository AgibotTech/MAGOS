"""Qwen3-1.7B batch8 tasks and exact counter dependencies.

Attention uses one task per (layer, kv_head, request), P=1. Each such task
writes its output/current KV and directly publishes one ordinary attention
completion. Its legacy arrival-counter allocation is retained but never used.
All other task partitioning and buffer-reuse dependencies are unchanged.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput,build_collective_graph
from .instructions import (
    BATCH, K_TILE, PARTITIONS, ROWS, UPGATE_ROWS, W_FINAL_SIGNAL, CounterLayout,
    AttnPartial, DownProj, LmHead, OProj, Qkv, RmsNormRow, UpGateSilu,
)


def build_workload(dims):
    layout = CounterLayout(dims)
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
        attention = layout.base(layer, 'attn_arrival')
        heads_per_chunk=512//(dims.gqa*dims.head_dim)
        assert heads_per_chunk==2 and layout.o_chunks==4
        for head in range(dims.kv_heads):
            needs = (Wait(qkv + head * dims.gqa, layout.tiles_per_head, count=dims.gqa),
                     Wait(qkv + dims.heads + head, layout.tiles_per_head),
                     Wait(qkv + dims.heads + dims.kv_heads + head, layout.tiles_per_head))
            for request in range(BATCH):
                for partition in range(PARTITIONS):
                    tasks.append(AttnPartial(layer=layer, kv_head=head, request=request,
                                             partition=partition, final_signal=attention+head//heads_per_chunk,
                                             waits=needs, signal=Signal(attention+head//heads_per_chunk)))
                # P=1: this task directly publishes one completed attention head.
        # An O tile reduces the whole q_dim, so it needs every head published.
        oproj = layout.base(layer, 'oproj')
        for tile in range(layout.hidden_tiles):
            tasks.append(OProj(layer=layer, start=tile, end=tile + 1,
                               n_chunks=layout.o_chunks,
                               waits=(Wait(attention, heads_per_chunk*BATCH, count=layout.o_chunks),),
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
                                    signal=Signal(upgate, K_TILE // UPGATE_ROWS)))
        down = layout.base(layer, 'down')
        tail=layout.base(layer,'down_tail')
        finished=layout.base(layer,'down_tail_done')
        for tile in range(114):
            tasks.append(DownProj(layer=layer,start=tile,end=tile+1,n_chunks=layout.down_chunks,
                                  waits=(Wait(upgate,K_TILE//UPGATE_ROWS,count=layout.down_chunks),),signal=Signal(down,128)))
        for tile in range(114,128):
            ids=tuple(range(len(tasks),len(tasks)+6))
            for part in range(6):
                tasks.append(DownProj(layer=layer,start=0,end=1,output_tile=tile,n_chunks=2,part=part,final=finished,
                                      waits=(Wait(upgate+2*part,K_TILE//UPGATE_ROWS,count=2),),signal=Signal(tail+tile-114)))
            outputs.append(CollectiveOutput(ids,tail+tile-114,6,finished,1,'last_arriver',W_FINAL_SIGNAL))
        previous=(Wait(down,114),Wait(finished,14))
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
