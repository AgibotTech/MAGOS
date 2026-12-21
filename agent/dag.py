"""Task dependencies and FIFO validation."""
from dataclasses import dataclass
import heapq
from importlib import import_module
from inspect import signature
import json
import lzma
from pathlib import Path

from megakernel_models.config import model_dimensions


@dataclass
class Task:
    id: int
    opcode: int
    words: tuple = ()
    tiles: int = 1
    group: tuple = ()


@dataclass(init=False)
class Graph:
    """Tasks sharing dependencies reuse one parent tuple."""

    tasks: list
    parent_sets: tuple
    parent_ids: tuple
    costs: list
    metadata: dict

    def __init__(self, tasks, parents, costs=None, metadata=None, *, parent_ids=None):
        """Accept parent rows or a table indexed by parent_ids."""
        self.tasks = tasks
        n = len(tasks)
        if any(type(t.id) is not int or t.id != i for i, t in enumerate(tasks)):
            raise ValueError("task IDs must enumerate the instruction stream")

        sets = {}
        indices = []
        for row in parents:
            row = tuple(row)
            if any(type(p) is not int or not 0 <= p < n for p in row):
                raise ValueError("invalid parent task ID")
            key = tuple(sorted(row))
            if len(set(key)) != len(key):
                raise ValueError("duplicate parent task ID")
            indices.append(sets.setdefault(key, len(sets)))
        if parent_ids is not None:
            parent_ids = tuple(parent_ids)
            if any(type(i) is not int or not 0 <= i < len(indices) for i in parent_ids):
                raise ValueError("invalid parent_set index")
            indices = [indices[i] for i in parent_ids]
        if len(indices) != n:
            raise ValueError("expected one parent set per task")

        self.parent_sets = tuple(sets)
        self.parent_ids = tuple(indices)
        self.parents = tuple(self.parent_sets[i] for i in indices)
        self.children_by_set = [[] for _ in sets]
        self.child_sets = [[] for _ in tasks]
        for task, i in enumerate(indices):
            self.children_by_set[i].append(task)
        for i, row in enumerate(self.parent_sets):
            for parent in row:
                self.child_sets[parent].append(i)
        self.costs = [float(t.tiles) for t in tasks] if costs is None else costs
        self.metadata = {} if metadata is None else metadata

    @classmethod
    def from_edges(cls, tasks, edges, costs=None, metadata=None):
        parents = [[] for _ in tasks]
        for parent, child in edges:
            if type(child) is not int or not 0 <= child < len(tasks):
                raise ValueError("invalid child task ID")
            parents[child].append(parent)
        return cls(tasks, parents, costs, metadata)

    def __len__(self):
        return len(self.tasks)

    @property
    def edges(self):
        return sum(map(len, self.parents))

    def children(self, task):
        for i in self.child_sets[task]:
            yield from self.children_by_set[i]


def dag_path(asset):
    plain = Path(asset) / "dag.json"
    return plain if plain.is_file() else plain.with_suffix(".json.xz")


def load(path):
    path = Path(path)
    if path.name == "dag.json" and not path.exists():
        path = dag_path(path.parent)
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        raw = json.load(stream)
    if raw.get("format") == "task-dag/xz":
        raw = json.loads(lzma.decompress(path.with_name(raw["payload"]).read_bytes()))
    tasks = [Task(t["id"], t["opcode"], tuple(t.get("words", ())),
                  t.get("tiles", 1), tuple(t.get("group", ()))) for t in raw["tasks"]]
    ids = (t["parent_set"] for t in raw["tasks"]) if "parent_sets" in raw else None
    parents = raw["parent_sets"] if ids is not None else raw["parents"]
    return Graph(tasks, parents, raw.get("costs"), raw.get("metadata"), parent_ids=ids)


def save(path, graph, *, costs=None, metadata=None):
    tasks = [dict(id=t.id, opcode=t.opcode, words=t.words, tiles=t.tiles,
                  group=t.group, parent_set=i) for t, i in zip(graph.tasks, graph.parent_ids)]
    value = dict(format="task-dag/1", metadata=graph.metadata if metadata is None else metadata,
                 parent_sets=graph.parent_sets, tasks=tasks, costs=graph.costs if costs is None else list(costs))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, separators=(",", ":")) + "\n"
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        stream.write(data)


def save_plan(path, queues, **metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = json.dumps(dict(format="worker-queues/1", workers=len(queues), **metadata))[:-1]
    path.write_text(prefix + ',"queues":[\n' + ',\n'.join(json.dumps(q, separators=(",", ":")) for q in queues) + '\n]}\n')


def load_plan(path, graph, workers=None):
    """Validate queues before launch."""
    document = json.loads(Path(path).read_text())
    queues = document.get('queues') if isinstance(document, dict) else document
    if not isinstance(queues, list) or not queues:
        raise ValueError('plan must contain a nonempty list of worker queues')
    if any(not isinstance(q, list) for q in queues):
        raise ValueError('each worker queue must be a list of task IDs')
    if isinstance(document, dict) and document.get("workers", len(queues)) != len(queues):
        raise ValueError("plan worker count disagrees with its queues")
    if workers is not None and len(queues) != workers:
        raise ValueError(f'plan has {len(queues)} workers; runtime uses {workers}')
    validate(graph, queues)
    return queues


def _cycle_witness(graph, chains, pending):
    """Trace unfinished edges back to a cycle."""
    fifo = {queue[pos]: (queue[pos - 1], worker, pos)
            for worker, queue in enumerate(chains) for pos in range(1, len(queue))}
    task = next(i for i, degree in enumerate(pending) if degree)
    seen, edges = {}, []
    while task not in seen:
        seen[task] = len(edges)
        if task in fifo and pending[fifo[task][0]]:
            parent, worker, pos = fifo[task]
            label = f"FIFO worker {worker}[{pos - 1}->{pos}]"
        else:
            parent = next(p for p in graph.parents[task] if pending[p])
            label = "DAG"
        edges.append(f" --{label}--> {task}")
        task = parent
    return str(task) + "".join(reversed(edges[seen[task]:]))


def linearize(graph, chains=(), ranks=None):
    """Topological order respecting both shared dependencies and optional FIFO edges."""
    n = len(graph)
    chains = tuple(chains)
    # Each task waits on at most one parent set and one FIFO predecessor.
    indegrees = [int(bool(p)) for p in graph.parents]
    counts = list(map(len, graph.parent_sets))
    following = [-1] * n
    for queue in chains:
        for left, right in zip(queue, queue[1:]):
            if following[left] != -1:
                raise ValueError('FIFO chains must be disjoint')
            following[left] = right
            indegrees[right] += 1
    if ranks is None:
        ranks = range(n)
    ready = [(ranks[t], t) for t, degree in enumerate(indegrees) if degree == 0]
    heapq.heapify(ready)

    def release(child):
        indegrees[child] -= 1
        if not indegrees[child]:
            heapq.heappush(ready, (ranks[child], child))

    order = []
    while ready:
        _, task = heapq.heappop(ready)
        order.append(task)
        for index in graph.child_sets[task]:
            counts[index] -= 1
            if counts[index] == 0:
                for child in graph.children_by_set[index]:
                    release(child)
        if following[task] != -1:
            release(following[task])
    if len(order) != n:
        raise ValueError("DAG + FIFO cycle: " + _cycle_witness(graph, chains, indegrees))
    return order


def validate(graph, queues):
    seen = bytearray(len(graph))
    for worker, queue in enumerate(queues):
        for pos, task in enumerate(queue):
            if type(task) is not int or not 0 <= task < len(seen):
                raise ValueError(f"invalid task ID {task!r} at worker {worker}[{pos}]")
            if seen[task]:
                raise ValueError(f"duplicate task {task} at worker {worker}[{pos}]")
            seen[task] = 1
    if 0 in seen:
        raise ValueError(f"missing task {seen.index(0)} in worker queues")
    linearize(graph, queues)


def round_robin(graph, workers):
    if workers <= 0:
        raise ValueError("workers must be positive")
    queues = [[] for _ in range(workers)]
    for i, task in enumerate(linearize(graph)):
        queues[i % workers].append(task)
    return queues


def target(asset):
    from megakernel_models import Asset

    spec = Asset(asset)
    return spec.config, spec.backend


def load_graph(asset, config, backend):
    """Prefer the published graph to rebuilding it from source."""
    path = dag_path(asset)
    if path.is_file():
        return load(path)
    build = import_module(backend + ".dag").build_graph
    return build(model_dimensions(config["model"])) if "dims" in signature(build).parameters else build()


def load_workload(asset, *, plan=None, with_cost=True):
    asset = Path(asset)
    config, backend = target(asset)
    graph = load_graph(asset, config, backend)
    queues = load_plan(plan or asset / "plan.json", graph, config["workers"])
    payload = load_costs(config, backend, graph) if with_cost else None
    return config, graph, queues, payload


def load_costs(config, backend, graph):
    costs = import_module(backend + ".cost")
    if hasattr(costs, "byte_counts"):
        return lambda context: costs.byte_counts(graph, context)
    dims = model_dimensions(config["model"])
    return lambda context: [costs.task_bytes(t, dims, context) for t in graph.tasks]
