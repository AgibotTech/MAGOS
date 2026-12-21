"""Qwen3.8-27B decode tasks, dependencies and published worker ordering."""
from collections import defaultdict

from Megatemplate.instruction import Signal, Wait
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from .instructions import (
    OP_ATTN_PARTIAL, W_LAYER, W_PARTITION, W_START,
    SharedNorm, BATCH, DOWN_K, DOWN_CHUNKS, BA_ROWS, BA_BLOCKS, CounterLayout, RmsQkvGate, OProjResidual, RmsUpGateSilu,
    DownProjResidual, RmsLmHead, RmsLinearIn, LinearState,
    LinearOutResidual, AttnPartial,
    OUT_ROWS, OP_QKV, OP_UPGATE, OP_LMHEAD, OP_LIN_IN, OPROJ_CHUNKS, LIN_OUT_CHUNKS, PARTITIONS, W_FINAL_SIGNAL,
)


def build_workload(dims):
    layout = CounterLayout(dims)
    tasks, outputs = [], []
    layout.ordinary_publications = {}
    previous = ()  # the embedding row is staged before launch
    full = set(dims.full_layers)

    def mlp(layer, mix_done):
        """Shared SwiGLU MLP; `mix_done` is the wait on the layer's mixing output."""
        norm = layout.base(layer, 'mlp_norm')
        for request in range(BATCH):
            tasks.append(SharedNorm(layer=layer, start=request, chunk=1, waits=mix_done, signal=Signal(norm, BATCH)))
        mix_done = (Wait(norm, BATCH),)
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
        # q_dim 6144 BF16 is 12 KB, wider than a 10 KB page, so O splits its
        # contraction and the last arriving chunk adds the residual once.
        for chunk in range(OPROJ_CHUNKS):
            for block in range(layout.o_blocks):
                tasks.append(OProjResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=OPROJ_CHUNKS,
                    # Every (request, kv_head) publishes its merged head once,
                    # so the target is 1 per counter and the wait covers all
                    # kv_heads * BATCH counters.
                    waits=tuple(Wait(attention + chunk * BATCH * (dims.kv_heads // OPROJ_CHUNKS) + start,
                                     1, count=min(32, BATCH * (dims.kv_heads // OPROJ_CHUNKS) - start))
                                for start in range(0, BATCH * (dims.kv_heads // OPROJ_CHUNKS), 32)),
                    signal=Signal(oproj, layout.o_blocks)))
        return (Wait(oproj, layout.o_blocks),)

    def linear_attention(layer):
        ready = layout.base(layer, 'lin_ready')
        lin_conv_read = layout.base(layer, 'lin_conv_read')
        lin_state = layout.base(layer, 'lin_state')
        lin_out = layout.base(layer, 'lin_out')
        rows = OUT_ROWS[OP_LIN_IN]
        key_tiles = dims.linear_key_head_dim // rows
        value_tiles = dims.linear_value_head_dim // rows
        arrivals = 2 * key_tiles + 2 * value_tiles + 2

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
                    tasks.append(LinearState(layer=layer, head=head, request=request,
                        publish=lin_state+request,
                        conv_reduce=lin_conv_read+request*dims.linear_key_heads+key_head,
                        waits=(Wait(ready+head, arrivals),),
                        signal=Signal(lin_state+request, dims.linear_value_heads)))
        reduction = layout.base(layer, 'lin_out_reduce')
        # value_dim 6144 BF16 does not fit a page either; same split as O.
        for chunk in range(LIN_OUT_CHUNKS):
            for block in range(layout.out_blocks):
                tasks.append(LinearOutResidual(
                    layer=layer, start=block, chunk=chunk, reduce_base=reduction,
                    n_chunks=LIN_OUT_CHUNKS,
                    waits=(Wait(lin_state, dims.linear_value_heads, count=BATCH),),
                    signal=Signal(lin_out, layout.out_blocks)))
        return (Wait(lin_out, layout.out_blocks),)

    for layer in range(dims.layers):
        norm = layout.base(layer, 'input_norm')
        for request in range(BATCH):
            tasks.append(SharedNorm(layer=layer, start=request, chunk=0, waits=previous, signal=Signal(norm, BATCH)))
        previous = (Wait(norm, BATCH),)
        mix_done = full_attention(layer) if layer in full else linear_attention(layer)
        previous = mlp(layer, mix_done)
    norm = layout.base(dims.layers, 'final_norm')
    for request in range(BATCH):
        tasks.append(SharedNorm(layer=dims.layers, start=request, chunk=2, waits=previous, signal=Signal(norm, BATCH)))
    previous = (Wait(norm, BATCH),)
    for block in range(dims.vocab // OUT_ROWS[OP_LMHEAD]):
        tasks.append(RmsLmHead(layer=dims.layers, start=block, waits=previous))
    return tasks, outputs, layout


def build_instructions(dims):
    return build_workload(dims)[0]


def build_graph(dims):
    tasks, outputs, layout = build_workload(dims)
    return build_collective_graph(tasks, outputs, layout.ordinary_publications)


def build_plan(graph, workers, spec):
    """Place each head’s K/V before Q and issue ready heads first."""
    from agent.schedule import rank_plan

    if spec["method"] != "head-major":
        raise ValueError("expected head-major ordering")
    queues = rank_plan(graph, workers, [1] * len(graph))
    projections = defaultdict(list)
    attention = defaultdict(list)
    for worker, queue in enumerate(queues):
        local_wave = defaultdict(int)
        for position, task_id in enumerate(queue):
            task = graph.tasks[task_id]
            layer = task.words[W_LAYER]
            if task.opcode == OP_QKV:
                local_wave[layer] += 1
                projections[layer].append((local_wave[layer], task.words[W_START], worker, position, task_id))
            elif task.opcode == OP_ATTN_PARTIAL:
                attention[layer].append((local_wave[layer], worker, position, task_id))

    for layer, slots in projections.items():
        # A head's 48 Q/gate and eight K/V tiles feed every request and
        # partition for that head. Put K/V before Q within each head.
        by_head = defaultdict(set)
        for _, _, _, task_id in attention[layer]:
            by_head[graph.tasks[task_id].words[W_START]].update(graph.parents[task_id])

        def projection_key(task_id):
            block = graph.tasks[task_id].words[W_START]
            return (block < 192, block)

        order = [task_id for head in sorted(by_head)
                 for task_id in sorted(by_head[head], key=projection_key)]
        if len(order) != 224 or set(order) != {slot[-1] for slot in slots}:
            raise ValueError(f"unexpected QKV projection tiles in layer {layer}")
        waves = {}
        for (wave, _, worker, position, _), task_id in zip(sorted(slots), order, strict=True):
            queues[worker][position] = task_id
            waves[task_id] = wave

        def readiness(task_id):
            words = graph.tasks[task_id].words
            return max(waves[i] for i in graph.parents[task_id]), words[W_START], words[W_PARTITION], task_id

        # Workers with one local projection can start attention in the
        # second projection wave. Give those slots the earliest ready heads.
        slots = sorted(attention[layer])
        order = sorted((slot[-1] for slot in slots), key=readiness)
        for (_, worker, position, _), task_id in zip(slots, order, strict=True):
            queues[worker][position] = task_id
    return queues, {"method": spec["method"]}
