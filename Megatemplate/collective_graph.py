"""Project counter waits onto ordinary producers and last-arriver contributors."""
from collections import Counter, defaultdict
from dataclasses import dataclass

from agent.dag import Graph, Task
from .instruction import MAX_WAITS, parse_header


@dataclass(frozen=True)
class CollectiveOutput:
    contributors: tuple
    arrival_counter: int
    arrival_target: int
    publication_counter: int
    publication_count: int
    owner: str
    publication_word: int


def _collectives(tasks, outputs, direct, wait_slots):
    arrivals = set()
    final = defaultdict(set)
    totals = Counter()
    for out in outputs:
        ids = tuple(out.contributors)
        arrival, publish = out.arrival_counter, out.publication_counter
        if (out.owner != "last_arriver" or out.publication_count != 1 or
                out.arrival_target != len(ids) or not ids or tuple(sorted(set(ids))) != ids):
            raise ValueError("expected ordered, unique contributors and one last-arriver publication")
        if min(arrival, publish) < 0 or arrival == publish:
            raise ValueError("arrival and publication require distinct nonnegative counters")
        if arrival in arrivals or direct.get(arrival) != set(ids):
            raise ValueError("collective must name every actual arrival producer exactly once")
        if publish in direct:
            raise ValueError("cannot mix collective and ordinary final publishers")
        for i in ids:
            task = tasks[i]
            waits, signal = parse_header(task.words, wait_slots=wait_slots)
            if signal is None or signal.base != arrival or signal.div != 1 or task.tiles != 1:
                raise ValueError("each contributor must increment the arrival counter once")
            word = out.publication_word
            if not 0 <= word < len(task.words) or task.words[word] != publish:
                raise ValueError("encoded final publication does not match declaration")
            if any(w.first <= arrival < w.first + w.count for w in waits):
                raise ValueError("contributor cannot wait on its own arrival counter")
        arrivals.add(arrival)
        final[publish].update(ids)
        totals[publish] += 1
    return final, totals


def build_collective_graph(instructions, outputs, ordinary_publications=None, *,
                           instruction_words=32, wait_slots=MAX_WAITS):
    explicit = ordinary_publications or {}
    tasks, indices, first_use = [], [], []
    patterns = {}
    direct = defaultdict(set)
    for i, inst in enumerate(instructions):
        start = getattr(inst, "start", 0)
        tiles = max(1, getattr(inst, "end", 1) - start)
        words = tuple(inst.encode().encode(instruction_words))
        tasks.append(Task(i, inst.opcode, words, tiles, (getattr(inst, "layer", 0), inst.opcode)))
        waits, signal = parse_header(words, wait_slots=wait_slots)
        key = tuple(waits)
        if key not in patterns:
            patterns[key] = len(patterns)
            first_use.append(i)
        indices.append(patterns[key])

        if i in explicit:
            counters = tuple(explicit[i])
            if (not counters or signal is None or signal.div != 1 or
                    counters != tuple(range(signal.base, signal.base + len(counters)))):
                raise ValueError("ordinary publications must be contiguous from the encoded signal")
            for counter in counters:
                direct[counter].add(i)
        elif signal is not None:
            for tile in range(start, start + tiles):
                direct[signal.base + tile // signal.div].add(i)

    if any(i < 0 or i >= len(tasks) for i in explicit):
        raise ValueError("ordinary publication task outside graph")
    final, totals = _collectives(tasks, outputs, direct, wait_slots)
    producers = direct | final
    parents = []
    # A producer before the first use also precedes every later use of the same waits.
    for waits, first in zip(patterns, first_use):
        deps = set()
        for wait in waits:
            for counter in range(wait.first, wait.first + wait.count):
                if counter not in producers:
                    raise ValueError("wait has no declared output producer")
                if counter in final and wait.target != totals[counter]:
                    raise ValueError("wait must cover all collective publications")
                deps.update(producers[counter])
        if deps and max(deps) >= first:
            raise ValueError("dependency points to self or later task")
        parents.append(deps)
    return Graph(tasks, parents, parent_ids=indices)
