"""Counter dependencies for normalization, projections and partitioned attention.

The last partition for each request and KV head merges its contributors and
publishes their output. O-projection waits for all required merged heads.
"""
from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph

# UpGate chunk groups placed between a Down chunk and the UpGate chunk it consumes.
# With one full-K Down chunk, all its UpGate producers necessarily precede it.
DOWN_LAG = 12

from .instructions import (  # noqa: E402
    BATCH, PARTITIONS, ATTN_QUERY_GROUPS, W_FINAL_SIGNAL, CounterLayout,
    AttnPartial, DownProjPartial, EmbeddingNormStats, OProjPartial,
    RmsLmHeadPartial, RmsQkvPartial, RmsUpGatePartial,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    tasks, outputs = [], []
    normst = layout.norm_counter(0)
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
            needs = (Wait(qkv + head * dims.gqa, layout.tiles_per_head, count=dims.gqa),
                     Wait(qkv + dims.heads + head, layout.tiles_per_head),
                     Wait(qkv + dims.heads + dims.kv_heads + head, layout.tiles_per_head))
            final = attention + head // layout.heads_per_chunk
            for request in range(BATCH):
                arrival = layout.arrival(layer, head, request)
                contributors = tuple(range(len(tasks), len(tasks) + PARTITIONS))
                for partition in range(PARTITIONS):
                    tasks.append(AttnPartial(layer=layer, kv_head=head, request=request,
                                             partition=partition, query_group=0, final_signal=final,
                                             waits=needs, signal=Signal(arrival)))
                outputs.append(CollectiveOutput(contributors, arrival, PARTITIONS, final,
                                                1, 'last_arriver', W_FINAL_SIGNAL))
        oproj, o_reduce = layout.base(layer, 'oproj'), layout.base(layer, 'oproj_reduce')
        publications = layout.heads_per_chunk * BATCH * ATTN_QUERY_GROUPS
        for chunk in range(layout.o_chunks):
            for tile in range(layout.hidden_tiles):
                tasks.append(OProjPartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                             reduce_base=o_reduce, n_chunks=layout.o_chunks,
                             waits=(Wait(attention + chunk, publications),),
                             signal=Signal(oproj, layout.hidden_tiles)))
        mlp_norm = layout.norm_counter(2 * layer + 1)
        tasks.append(EmbeddingNormStats(layer=layer, site=2 * layer + 1,
                     waits=(Wait(oproj, layout.hidden_tiles),), signal=Signal(mlp_norm)))
        upgate, u_reduce = layout.base(layer, 'upgate_chunk'), layout.base(layer, 'upgate_reduce')
        down, d_reduce = layout.base(layer, 'down'), layout.base(layer, 'down_reduce')

        def upgate_chunk(down_chunk):
            first = down_chunk * layout.upgate_per_chunk
            for tile in range(first, first + layout.upgate_per_chunk):
                for chunk in range(layout.upgate_chunks):
                    tasks.append(RmsUpGatePartial(layer=layer, start=tile, end=tile + 1, chunk=chunk,
                                 reduce_base=u_reduce, n_chunks=layout.upgate_chunks,
                                 waits=(Wait(mlp_norm, 1),),
                                 signal=Signal(upgate, layout.upgate_per_chunk)))

        def down_chunk_tasks(down_chunk):
            for tile in range(layout.hidden_tiles):
                tasks.append(DownProjPartial(layer=layer, start=tile, end=tile + 1, chunk=down_chunk,
                             reduce_base=d_reduce, n_chunks=layout.down_chunks,
                             waits=(Wait(upgate + down_chunk, layout.upgate_per_chunk),),
                             signal=Signal(down, layout.hidden_tiles)))

        lag = min(DOWN_LAG, layout.down_chunks)
        for c in range(layout.down_chunks + lag):
            if c < layout.down_chunks:
                upgate_chunk(c)
            if c >= lag:
                down_chunk_tasks(c - lag)
        next_norm = layout.norm_counter(2 * layer + 2)
        tasks.append(EmbeddingNormStats(layer=layer + 1, site=2 * layer + 2,
                     waits=(Wait(down, layout.hidden_tiles),), signal=Signal(next_norm)))
        previous = (Wait(next_norm, 1),)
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
