"""Nominal task payload including FP32 residuals and split-attention workspace."""

from agent.paths import ROOT
from ....config import LlamaDims

DIMS = LlamaDims.from_json(ROOT / "megakernel_models/llama32_1b/hf_config.json")


def byte_counts(graph, context):
    d = DIMS
    counts = []
    for task in graph.tasks:
        op, *args = task.words
        if op == 2:
            parts, part = args[2:4]
            tiles = context // 16 + 1
            lo, hi = (
                (tiles * part // parts) * 16,
                min(context + 1, (tiles * (part + 1) // parts) * 16),
            )
            elements = 2 * (hi - lo) * d.head_dim + d.gqa * d.head_dim
            # Charge the write and final read of each FP32 partial to its producer.
            if parts > 1:
                elements += 4 * d.gqa * (d.head_dim + 2)
            if part == parts - 1:
                elements += d.gqa * d.head_dim
        elif op == 5:
            rows = 16 * args[1]
            # Count in two-byte units. RMSNorm reads FP32 hidden and BF16 gains.
            elements = 2 * rows * d.hidden + 3 * d.hidden + rows
        else:
            start, end = args[:2] if op == 7 else args[1:3]
            rows = (end - start) * 16
            elements = rows * d.hidden
            # O and DOWN each read the activation and update FP32 residual rows.
            elements += d.hidden + 4 * rows if op in (4, 6) else 3 * d.hidden + rows
        counts.append(elements * 2)
    return counts
