"""Nominal GMEM bytes for the Hazy single-partition latency stream."""

from agent.paths import ROOT
from .....config import LlamaDims

DIMS = LlamaDims.from_json(ROOT / "megakernel_models/llama32_1b/hf_config.json")


def byte_counts(graph, context):
    d = DIMS
    counts = []
    for task in graph.tasks:
        op, *args = task.words
        if op == 2:
            elements = 2 * (context + 1) * d.head_dim + 2 * d.gqa * d.head_dim
        elif op == 5:
            rows = 16 * args[1]
            elements = 2 * rows * d.hidden + 2 * d.hidden + rows
        else:
            start, end = args[:2] if op == 7 else args[1:3]
            rows = (end - start) * 16
            elements = rows * d.hidden
            elements += d.hidden + 2 * rows if op in (4, 6) else 2 * d.hidden + rows
        counts.append(elements * 2)
    return counts
