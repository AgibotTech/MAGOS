"""Batch8 Llama-3.2-1B decode tasks and exact counter dependencies; independent of workers.

One fixed tile/partition policy serves every context. Attention final
publication belongs to the last arriving partition of each (kv_head, request);
the DAG includes all contributors. Split-K finalization belongs to the last
arriving chunk of an output tile; every chunk task is a producer of the tile's
publication, so a consumer of the published counter depends on all chunks.

Order inside a layer: QKV (chunks of a tile adjacent), attention, O (chunk
major, so chunk 0 starts on the first four KV heads), then UpGate and Down
interleaved per Down chunk: the 64 UpGate tiles that produce intermediate
columns [1024 c, 1024 c + 1024) are followed by the 64 Down tiles of chunk c,
which consume exactly those columns (batch1 measured this interleave closing
the layer-boundary DRAM gaps).
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
# UpGate chunk groups placed between a Down chunk and the UpGate chunk it consumes.
DOWN_LAG = 2

from .instructions import (
    BATCH, PARTITIONS, W_FINAL_SIGNAL, CounterLayout,
    AttnPartial, DownProjPartial, EmbeddingNormStats, OProjPartial,
    RmsLmHeadPartial, RmsQkvPartial, RmsUpGatePartial,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    tasks, outputs = [], []
    normst = layout.base(0, 'normst')
    tasks.append(EmbeddingNormStats(signal=Signal(normst)))
    previous = (Wait(normst, 1),)
    for layer in range(dims.layers):
        qkv, qkv_reduce = layout.base(layer, 'qkv_head'), layout.base(layer, 'qkv_reduce')
        for tile in range(layout.qkv_tiles):
            for chunk in range(layout.qkv_chunks):
                tasks.append(RmsQkvPartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                             reduce_base=qkv_reduce, n_chunks=layout.qkv_chunks, waits=previous,
                             signal=Signal(qkv, layout.tiles_per_head)))
        attention = layout.base(layer, 'attn')
        for head in range(dims.kv_heads):
            # Every QKV chunk task publishes its fp32 partial; attention sums the chunks.
            per_head = layout.tiles_per_head * layout.qkv_chunks
            needs = (Wait(qkv + head * dims.gqa, per_head, count=dims.gqa),
                     Wait(qkv + dims.heads + head, per_head),
                     Wait(qkv + dims.heads + dims.kv_heads + head, per_head))
            final = attention + head // layout.heads_per_chunk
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
        publications = layout.heads_per_chunk * BATCH
        for chunk in range(layout.o_chunks):
            for tile in range(layout.hidden_tiles):
                tasks.append(OProjPartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                             reduce_base=o_reduce, n_chunks=layout.o_chunks,
                             waits=(Wait(attention + chunk, publications),),
                             signal=Signal(oproj, layout.hidden_tiles)))
        upgate, u_reduce = layout.base(layer, 'upgate_chunk'), layout.base(layer, 'upgate_reduce')
        down, d_reduce = layout.base(layer, 'down'), layout.base(layer, 'down_reduce')

        def upgate_chunk(down_chunk):
            first = down_chunk * layout.upgate_per_chunk
            for tile in range(first, first + layout.upgate_per_chunk):
                for chunk in range(layout.upgate_chunks):
                    tasks.append(RmsUpGatePartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                                 reduce_base=u_reduce, n_chunks=layout.upgate_chunks,
                                 waits=(Wait(oproj, layout.hidden_tiles),),
                                 signal=Signal(upgate, layout.upgate_per_chunk)))

        def down_chunk_tasks(down_chunk):
            for tile in range(layout.hidden_tiles):
                tasks.append(DownProjPartial(layer=layer, start=tile, end=tile + 1, chunk=down_chunk,
                             reduce_base=d_reduce, n_chunks=layout.down_chunks,
                             waits=(Wait(upgate + down_chunk, layout.upgate_per_chunk),),
                             signal=Signal(down, layout.hidden_tiles)))

        # Down chunk c follows UpGate chunk c + DOWN_LAG, so its producers were
        # dealt DOWN_LAG chunk groups earlier and a Down task rarely waits while
        # holding its weight pages.
        lag = min(DOWN_LAG, layout.down_chunks)
        for c in range(layout.down_chunks + lag):
            if c < layout.down_chunks:
                upgate_chunk(c)
            if c >= lag:
                down_chunk_tasks(c - lag)
        previous = (Wait(down, layout.hidden_tiles),)
    lm_reduce = layout.base(dims.layers, 'lm_reduce')
    for tile in range(layout.lm_tiles):
        for chunk in range(layout.lm_chunks):
            tasks.append(RmsLmHeadPartial(layer=dims.layers, start=tile, end=tile + 1, chunk=chunk,
                         reduce_base=lm_reduce, n_chunks=layout.lm_chunks, waits=previous))
    return tasks, outputs


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs = build_workload(dims)
    return build_collective_graph(tasks, outputs)
