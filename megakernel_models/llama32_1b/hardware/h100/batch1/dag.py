"""Build the Llama latency instruction stream and its device-side dependencies."""

import argparse
from itertools import groupby
from pathlib import Path
from agent.dag import Graph, Task, save, save_plan, validate
from agent.cost import mean_task_bytes
from .cost import DIMS, byte_counts

QKV, ATTENTION, OUTPUT, UPGATE, DOWN, LM_HEAD = 1, 2, 4, 5, 6, 7
ATTENTION_PARTITIONS = 12
OUTPUT_TASKS = 96
UPGATE_TASKS = 128
DOWN_TASKS_PER_BANK = 32
DOWN_BANK_ORDER = (1, 0, 3, 2)
WORKERS = 132
CONTEXTS = (16, 128, 1024, 8192)


def spans(blocks, workers=WORKERS):
    return [
        (round(i * (blocks / workers)), round((i + 1) * (blocks / workers)))
        for i in range(workers)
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
        query_blocks = d.hidden // 16
        groups = [(start, start + 2) for start in range(0, query_blocks, 2)]
        groups.extend(
            (start, start + 1) for start in range(query_blocks, d.qkv_dim // 16)
        )
        for start, end in groups:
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
            for part in range(ATTENTION_PARTITIONS):
                attention.append(
                    add(
                        [ATTENTION, layer, head, ATTENTION_PARTITIONS, part],
                        sorted(deps),
                        layer,
                    )
                )
        output = [
            add([OUTPUT, layer, start, end, 0], attention, layer)
            for start, end in spans(d.hidden // 16, OUTPUT_TASKS)
        ]
        upgate = []
        for worker in range(UPGATE_TASKS):
            blocks = list(range(worker, d.inter // 16, UPGATE_TASKS))
            upgate.append(add([UPGATE, layer, len(blocks), *blocks], output, layer))
        previous = []
        count = d.hidden // 16
        for bank in range(d.n_down_chunks):
            for start, end in spans(count, DOWN_TASKS_PER_BANK):
                previous.append(add([DOWN, layer, start, end, bank], upgate, layer))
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


def projection_queues(graph, workers=WORKERS, bank_order=DOWN_BANK_ORDER):
    """Preserve the worker rotation and group Q, K and V tiles by GQA head."""
    queues = [[] for _ in range(workers)]
    for (_, opcode), group in groupby(graph.tasks, key=lambda task: task.group):
        tasks = list(group)
        first_worker = tasks[0].id
        if opcode == QKV:

            def qkv_order(task):
                block = task.words[2]
                query = block < 128
                head = block // 16 if query else (block % 32) // 4
                return head, block

            tasks.sort(key=qkv_order)
        elif opcode == OUTPUT:
            tasks.sort(key=lambda task: task.words[3] - task.words[2], reverse=True)
        elif opcode == DOWN:
            # Preserve row order within each K bank and the layer's worker rotation.
            tasks.sort(key=lambda task: bank_order.index(task.words[4]))
        for offset, task in enumerate(tasks):
            queues[(first_worker + offset) % workers].append(task.id)
    return queues


def build_plan(graph, workers, spec):
    if spec["method"] != "head-heavy":
        raise ValueError("expected head-heavy ordering")
    order = spec["down_bank_order"]
    return projection_queues(graph, workers, order), dict(method=spec["method"], down_bank_order=order)


def export(directory):
    graph = build_graph()
    queues = projection_queues(graph)
    validate(graph, queues)
    directory.mkdir(parents=True, exist_ok=True)
    save(directory / "dag.json.xz", graph, metadata=graph.metadata)
    save_plan(
        directory / "plan.json", queues, method="head-heavy", down_bank_order=DOWN_BANK_ORDER
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
