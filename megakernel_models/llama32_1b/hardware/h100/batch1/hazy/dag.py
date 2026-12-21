"""Build the Llama latency instruction stream and its device-side dependencies."""

import argparse
from pathlib import Path
from agent.dag import Graph, Task, save, save_plan, validate
from agent.cost import mean_task_bytes
from .cost import DIMS, byte_counts

QKV, ATTENTION, OUTPUT, UPGATE, DOWN, LM_HEAD = 1, 2, 4, 5, 6, 7
WORKERS = 132
CONTEXTS = (16, 128, 1024, 8192)


def spans(blocks):
    return [
        (round(i * (blocks / WORKERS)), round((i + 1) * (blocks / WORKERS)))
        for i in range(WORKERS)
    ]


def build_graph():
    d = DIMS
    tasks, parents = [], []

    def add(words, dependencies, layer):
        index = len(tasks)
        tasks.append(Task(index, words[0], tuple(words), group=(layer, words[0])))
        parents.append(tuple(dependencies))
        return index

    previous = []
    for layer in range(d.layers):
        producers = []
        for start, end in spans(d.qkv_dim // 16):
            task = add([QKV, layer, start, end], previous, layer)
            producers.extend([task] * (end - start))
        attention = []
        for head in range(d.kv_heads):
            heads = [
                *range(head * d.gqa, (head + 1) * d.gqa),
                d.heads + head,
                d.heads + d.kv_heads + head,
            ]
            deps = {producers[h * 4 + offset] for h in heads for offset in range(4)}
            attention.append(add([ATTENTION, layer, head, 1, 0], sorted(deps), layer))
        output = [
            add([OUTPUT, layer, block, block + 1, 0], attention, layer)
            for block in range(d.hidden // 16)
        ]
        upgate = []
        for worker in range(WORKERS):
            blocks = list(range(worker, d.inter // 16, WORKERS))
            upgate.append(add([UPGATE, layer, len(blocks), *blocks], output, layer))
        previous = []
        count = d.hidden // 16
        assigned = 0
        for worker in range(WORKERS):
            bank, start = divmod(assigned, count)
            jobs = round((count * d.n_down_chunks - assigned) / (WORKERS - worker))
            end = min(start + jobs, count)
            # Preserve Hazy's host-side dependency on all readers of the residual.
            # The device waits on the corresponding K2048 activation bank.
            previous.append(add([DOWN, layer, start, end, bank], upgate, layer))
            assigned += end - start
        assert assigned == count * d.n_down_chunks
    for start, end in spans(d.vocab // 16):
        add([LM_HEAD, start, end], previous, d.layers)
    graph = Graph(
        tasks,
        parents,
        [],
        dict(model="llama32_1b", hardware="h100", batch=1, contexts=list(CONTEXTS)),
    )
    graph.costs = mean_task_bytes(graph, (byte_counts(graph, ctx) for ctx in CONTEXTS))
    return graph


def build_plan(graph, workers, spec):
    if spec["method"] != "hazy_latency_round_robin":
        raise ValueError("expected Hazy latency round-robin ordering")
    queues = [list(range(worker, len(graph), workers)) for worker in range(workers)]
    return queues, dict(method=spec["method"])


def export(directory):
    graph = build_graph()
    queues, metadata = build_plan(graph, WORKERS, {"method": "hazy_latency_round_robin"})
    validate(graph, queues)
    directory.mkdir(parents=True, exist_ok=True)
    save(directory / "dag.json.xz", graph, metadata=graph.metadata)
    save_plan(directory / "plan.json", queues, **metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
