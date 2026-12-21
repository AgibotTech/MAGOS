"""Batch8 Qwen decode tasks and exact counter dependencies; independent of workers.

One fixed tile/partition policy serves every context. Attention final
publication belongs to the last arriving partition of each (kv_head, request);
the DAG includes all contributors. O/Down split-K finalization belongs to the
last arriving chunk of an output tile; every chunk task is a producer.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    BATCH, PARTITIONS, ROWS, UPGATE_ROWS, W_FINAL_SIGNAL, CounterLayout,
    AttnPartial, DownProjPartial, OProjPartial, RmsLmHead, RmsQkv, RmsUpGateSilu,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    heads_per_chunk = dims.kv_heads // layout.o_chunks
    tasks, outputs = [], []
    previous = ()  # initial embeddings are ready before kernel launch
    for layer in range(dims.layers):
        qkv = layout.base(layer, 'qkv_head')
        for tile in range(dims.qkv_dim // ROWS):
            tasks.append(RmsQkv(layer=layer, start=tile, end=tile + 1, waits=previous,
                                signal=Signal(qkv, layout.tiles_per_head)))
        attention = layout.base(layer, 'attn')
        for head in range(dims.kv_heads):
            needs = (Wait(qkv + head * dims.gqa, layout.tiles_per_head, count=dims.gqa),
                     Wait(qkv + dims.heads + head, layout.tiles_per_head),
                     Wait(qkv + dims.heads + dims.kv_heads + head, layout.tiles_per_head))
            final = attention + head // heads_per_chunk
            for request in range(BATCH):
                arrival = layout.arrival(layer, head, request)
                contributors = tuple(range(len(tasks), len(tasks) + PARTITIONS))
                for partition in range(PARTITIONS):
                    tasks.append(AttnPartial(layer=layer, kv_head=head, request=request,
                                             partition=partition, final_signal=final,
                                             waits=needs, signal=Signal(arrival)))
                outputs.append(CollectiveOutput(contributors, arrival, PARTITIONS, final,
                                                1, 'last_arriver', W_FINAL_SIGNAL))
        oproj, o_reduce = layout.base(layer, 'oproj'), layout.base(layer, 'oproj_reduce')
        publications = heads_per_chunk * BATCH
        for chunk in range(layout.o_chunks):
            for tile in range(layout.hidden_tiles):
                tasks.append(OProjPartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                             reduce_base=o_reduce, n_chunks=layout.o_chunks,
                             waits=(Wait(attention + chunk, publications),),
                             signal=Signal(oproj, layout.hidden_tiles)))
        upgate = layout.base(layer, 'upgate_chunk')
        for tile in range(dims.inter // UPGATE_ROWS):
            tasks.append(RmsUpGateSilu(layer=layer, start=tile, end=tile + 1,
                         waits=(Wait(oproj, layout.hidden_tiles),),
                         signal=Signal(upgate, layout.upgate_per_chunk)))
        down, d_reduce = layout.base(layer, 'down'), layout.base(layer, 'down_reduce')
        for chunk in range(layout.down_chunks):
            for tile in range(layout.hidden_tiles):
                tasks.append(DownProjPartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                             reduce_base=d_reduce, n_chunks=layout.down_chunks,
                             waits=(Wait(upgate + chunk, layout.upgate_per_chunk),),
                             signal=Signal(down, layout.hidden_tiles)))
        previous = (Wait(down, layout.hidden_tiles),)
    for tile in range(dims.vocab // ROWS):
        tasks.append(RmsLmHead(layer=dims.layers, start=tile, end=tile + 1, waits=previous))
    return tasks, outputs


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs = build_workload(dims)
    return build_collective_graph(tasks, outputs)
