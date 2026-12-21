"""Discrete opcode and layer costs for critical-path scheduling."""
import itertools
import json
import math
from collections import Counter
from pathlib import Path


def mean_task_bytes(graph, byte_vectors):
    totals = [0.] * len(graph)
    contexts = 0
    for values in byte_vectors:
        if len(values) != len(graph):
            raise ValueError("expected one byte count per task")
        for i, value in enumerate(values):
            if not math.isfinite(value) or value < 0:
                raise ValueError("byte counts must be finite and nonnegative")
            totals[i] += value
        contexts += 1
    if not contexts:
        raise ValueError("at least one context required")
    return [total / contexts for total in totals]


def _base(spec):
    if not isinstance(spec, dict) or spec.keys() - {"base", "global", "layers"}:
        raise ValueError("expected a model with base, global and/or layers")
    base = spec.get("base", "bytes")
    if base not in ("unit", "bytes"):
        raise ValueError("base must be unit or bytes")
    return base


def _coefficient(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("cost coefficients must be finite and positive")
    return value


def expand_costs(spec):
    """Expand only the discrete axes the caller supplies."""
    base = _base(spec)
    scopes = [(None, spec.get("global", {})), *spec.get("layers", {}).items()]
    axes = []
    for layer, opcodes in scopes:
        for opcode, value in opcodes.items():
            options = value if isinstance(value, list) else [value]
            if not options:
                raise ValueError("an opcode search needs at least one option")
            axes.append((layer, opcode, tuple(map(_coefficient, options))))
    for values in itertools.product(*(options for _, _, options in axes)):
        model = {"base": base}
        for (layer, opcode, _), value in zip(axes, values):
            if layer is None:
                weights = model.setdefault("global", {})
            else:
                weights = model.setdefault("layers", {}).setdefault(str(layer), {})
            weights[str(opcode)] = value
        yield model


def cost_candidates(sources):
    """Accept built-in bases or JSON files containing a discrete model."""
    for source in sources:
        spec = {"base": source} if source in ("bytes", "unit") else json.loads(Path(source).read_text())
        yield from expand_costs(spec)


def _weights(model):
    weights = {int(op): _coefficient(v) for op, v in model.get("global", {}).items()}
    layers = {(int(layer), int(op)): _coefficient(v) for layer, ops in model.get("layers", {}).items()
              for op, v in ops.items()}
    return weights, layers


def task_costs(graph, byte_costs, model=None):
    """Resolve one concrete model. Layer overrides replace global coefficients."""
    if model is None:
        model = {}
    byte_based = _base(model) == "bytes"
    if byte_based and (byte_costs is None or len(byte_costs) != len(graph)):
        raise ValueError("bytes model requires mean byte counts for this DAG")
    weights, layers = _weights(model)
    missing_ops, missing_pairs = set(weights), set(layers)
    costs = []
    for task in graph.tasks:
        op = task.opcode
        missing_ops.discard(op)
        k = weights.get(op, 1)
        if layers:
            if len(task.group) != 2 or task.group[1] != op:
                raise ValueError("layer overrides require task.group == (layer, opcode)")
            pair = (task.group[0], op)
            missing_pairs.discard(pair)
            k = layers.get(pair, k)
        costs.append(k * byte_costs[task.id] if byte_based else k)
    if missing_ops or missing_pairs:
        raise ValueError(f"unknown opcodes {missing_ops} or (layer, opcode) pairs {missing_pairs}")
    return costs


def rebase_cost_model(old_graph, old_bytes, model, new_graph):
    """Carry comparable opcode/layer prices onto a repartitioned DAG."""
    # Global absolute prices use the opcode's mean reference bytes. Explicit
    # layer prices use the mean for that (layer, opcode) instead.
    base = _base(model)
    weights, scoped = _weights(model)
    if base == "unit":
        counts, totals = Counter(), Counter()
        for task, size in zip(old_graph.tasks, old_bytes, strict=True):
            if not math.isfinite(size) or size < 0:
                raise ValueError("reference byte counts must be finite and nonnegative")
            for key in (task.opcode, task.group):
                counts[key] += 1
                totals[key] += size
        weights = {op: weights.get(op, 1) * counts[op] / totals[op]
                   for op in {t.opcode for t in old_graph.tasks} if totals[op]}
        scoped = {pair: k * counts[pair] / totals[pair] for pair, k in scoped.items() if totals[pair]}
    result = {"base": "bytes"}
    for op in sorted({t.opcode for t in new_graph.tasks} & weights.keys()):
        result.setdefault("global", {})[str(op)] = weights[op]
    for layer, op in sorted({t.group for t in new_graph.tasks} & scoped.keys()):
        result.setdefault("layers", {}).setdefault(str(layer), {})[str(op)] = scoped[layer, op]
    return result
