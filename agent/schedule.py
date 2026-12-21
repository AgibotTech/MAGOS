"""Check, build, estimate or benchmark worker queues."""
from datetime import datetime
from importlib import import_module
import heapq
import json
import math
from pathlib import Path

from .cost import cost_candidates, mean_task_bytes, task_costs
from .dag import (dag_path, linearize, load_costs, load_graph, load_plan, load_workload,
                  round_robin, save_plan, target, validate)
from .log import record_trial, write_json
from .paths import local_runtime


def critical_path_ranks(graph, weights, queues=()):
    """Longest weighted suffix per task, optionally constrained by a fixed FIFO plan."""
    ranks = list(weights)
    queues = tuple(queues)
    following = {p: t for q in queues for p, t in zip(q, q[1:])}
    set_max = [0.] * len(graph.parent_sets)
    for task in reversed(linearize(graph, queues)):
        # All children of each outgoing set have already contributed their ranks.
        suffix = ranks[following[task]] if task in following else 0.
        for i in graph.child_sets[task]:
            suffix = max(suffix, set_max[i])
        if suffix:
            ranks[task] += suffix
        i = graph.parent_ids[task]
        set_max[i] = max(set_max[i], ranks[task])
    if any(not math.isfinite(x) for x in ranks):
        raise ValueError('critical path weight overflow')
    return ranks


def rank_plan(graph, workers, costs):
    """Assign the highest-ranked ready task to the least loaded worker."""
    if workers < 1:
        raise ValueError("at least one worker required")
    if len(costs) != len(graph) or any(not math.isfinite(c) or c < 0 for c in costs):
        raise ValueError("expected one finite nonnegative cost per task")
    ranks = critical_path_ranks(graph, costs)
    order = linearize(graph, ranks=[-rank for rank in ranks])
    heap = [(0., worker) for worker in range(workers)]
    queues = [[] for _ in heap]
    for task in order:
        load, worker = heap[0]
        finish = load + costs[task]
        if not math.isfinite(finish):
            raise ValueError("worker cost overflow")
        queues[worker].append(task)
        heapq.heapreplace(heap, (finish, worker))
    return queues


def earliest_finish_plan(graph, workers, ticks):
    """Choose the lowest worker ID among those with the earliest finish."""
    ranks = critical_path_ranks(graph, ticks)
    order = linearize(graph, ranks=[-rank for rank in ranks])
    release = [0] * len(graph.parent_sets)
    available = [0] * workers
    queues = [[] for _ in available]
    for task in order:
        ready = release[graph.parent_ids[task]]
        worker = min(range(workers), key=lambda w: max(available[w], ready))
        finish = max(available[worker], ready) + ticks[task]
        available[worker] = finish
        queues[worker].append(task)
        for i in graph.child_sets[task]:
            release[i] = max(release[i], finish)
    return queues


def rebuild(asset, output, *, generate=False, sources=None):
    """Build queues without reading an existing plan."""
    asset = Path(asset)
    cfg, backend = target(asset)
    spec = cfg.get("schedule", {})
    method = spec.get("method")
    if not generate and not method:
        raise ValueError(f"No reconstruction recipe for {asset}")
    source = dag_path(asset)
    if Path(output).resolve() in {p.resolve() for p in (source, asset / "config.yaml")}:
        raise ValueError("output would overwrite a reconstruction input")
    workers = cfg["workers"]
    graph = load_graph(asset, cfg, backend)
    if (generate and not sources) or (not generate and method == "round_robin"):
        queues, metadata = round_robin(graph, workers), dict(method="round_robin")
    elif generate:
        models = cost_candidates(sources)
        model = next(models)
        if next(models, None) is not None:
            raise ValueError("--generate needs exactly one concrete cost model")
        counts = None
        if model["base"] == "bytes":
            payload = load_costs(cfg, backend, graph)
            counts = mean_task_bytes(graph, (payload(c) for c in cfg["contexts"]))
        queues = rank_plan(graph, workers, task_costs(graph, counts, model))
        metadata = dict(method="rank", cost_spec=model)
    elif method == "rank" and spec.get("base") == "unit":
        queues = rank_plan(graph, workers, [1] * len(graph))
        metadata = dict(method=method, alpha={}, cost_spec={"base": "unit"},
                        cost_arithmetic="integer_ticks", integer_ticks={"multiplier": "1", "exact_integer_ticks": True})
    else:
        build = getattr(import_module(backend + ".dag"), "build_plan", None)
        if not build:
            raise ValueError(f"No reconstruction recipe for {asset} with method {method}")
        queues, metadata = build(graph, workers, spec)
    validate(graph, queues)
    save_plan(output, queues, **metadata)


def run_search(graph, initial, byte_costs, models, evaluate, output, *, plan=None):
    """Measure the current FIFO first. Reuse identical queue observations within this run."""
    manual = load_plan(plan, graph, len(initial)) if plan is not None else None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    seen = {}
    best = None
    failed = 0

    def measure(queues, method, cost_spec=None):
        nonlocal best
        key = tuple(map(tuple, queues))
        if key in seen:
            record_trial(output, "duplicate", method=method, cost_spec=cost_spec,
                         representative_method=seen[key][0], representative_cost_spec=seen[key][1])
            return
        validate(graph, queues)
        result = evaluate(queues)
        score = result["score"]
        if not math.isfinite(score) or score <= 0:
            raise ValueError("evaluation must return a finite positive score")
        record_trial(output, "measured", method=method, cost_spec=cost_spec, **result)
        seen[key] = (method, cost_spec)
        if best is None or score < best["score"]:
            best = dict(method=method, cost_spec=cost_spec, score=score)
            metadata = dict(method=method)
            if cost_spec is not None:
                metadata["cost_spec"] = cost_spec
            save_plan(output / "best_plan.json", queues, **metadata)
            write_json(output / "best_measurements.json", result)

    measure(initial, "initial_reference")
    if manual is not None:
        record_trial(output, "manual_plan", plan_path=str(plan))
        measure(manual, "manual")
    completed = 0
    for cost_spec in models:
        try:
            queues = rank_plan(graph, len(initial), task_costs(graph, byte_costs, cost_spec))
            measure(queues, "rank", cost_spec)
            completed += 1
        except Exception as error:
            failed += 1
            record_trial(output, "failed", cost_spec=cost_spec, error=str(error))
    if failed and not completed and manual is None:
        raise RuntimeError(f"all candidate evaluations failed; see {output / 'trials.jsonl'}")
    return dict(**best, measured_plans=len(seen), failed=failed)


def model_report(cfg, graph, queues, payload, context, models):
    from Megatemplate.hardware import load_hardware

    hw = load_hardware(cfg["hardware"]).device
    if context < 0:
        raise ValueError("expected a nonnegative context")
    counts = payload(context)
    if len(counts) != len(graph) or any(not math.isfinite(b) or b < 0 for b in counts):
        raise ValueError("one finite nonnegative byte count required per task")
    bytes_per_us = 1000 * hw.gmem_bandwidth_gbps
    durations = [b * hw.sm_count / bytes_per_us for b in counts]

    def chain(plan=()):
        return max(critical_path_ranks(graph, durations, plan), default=0.)

    total = sum(counts)
    result = dict(logical_task_bytes=total, work_bound_us=total / bytes_per_us,
                  dag_chain_bound_us=chain(), cost_trials=[])
    result["makespan_us"] = chain(queues)
    if models:
        b = mean_task_bytes(graph, (payload(c) for c in cfg["contexts"]))
        for model in models:
            candidate = rank_plan(graph, len(queues), task_costs(graph, b, model))
            duration = result["makespan_us"] if candidate == queues else chain(candidate)
            result["cost_trials"].append(dict(cost_spec=model, same_fifo=candidate == queues,
                                               makespan_us=duration))
    return result


def arguments(parser):
    parser.add_argument("--asset", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check coverage and DAG + FIFO cycles on CPU")
    mode.add_argument("--rebuild", type=Path, metavar="FILE", help="reconstruct a published plan on CPU")
    mode.add_argument("--generate", type=Path, metavar="FILE", help="write RR or one --cost-model plan on CPU")
    mode.add_argument("--estimate", type=int, metavar="CONTEXT", help="estimate byte costs on CPU")
    parser.add_argument("--cost-model", nargs="+", metavar="MODEL", help="bytes, unit or opcode/layer JSON")
    parser.add_argument("--plan", type=Path, help="hand-edited FIFO to check, estimate or measure")
    parser.add_argument("--model", type=Path, help="checkpoint directory for benchmarking")
    parser.add_argument("--output", type=Path, help="new directory for measurements and best plan")


def run(args):
    if args.check_only or args.rebuild or args.generate or args.estimate is not None:
        if args.model or args.output:
            raise ValueError("--model and --output are for GPU measurements")
    if (args.rebuild or args.check_only) and args.cost_model:
        raise ValueError("--cost-model is for generation, estimation or measurement")
    if args.rebuild or args.generate:
        if args.plan:
            raise ValueError("building queues does not take an input --plan")
        rebuild(args.asset, args.rebuild or args.generate, generate=bool(args.generate), sources=args.cost_model)
        return
    if args.check_only or args.estimate is not None:
        cfg, graph, queues, payload = load_workload(args.asset, plan=args.plan, with_cost=not args.check_only)
        if args.check_only:
            print(f"Acyclic: {len(graph)} tasks, {len(queues)} worker FIFOs")
        else:
            models = cost_candidates(args.cost_model) if args.cost_model else ()
            result = model_report(cfg, graph, queues, payload, args.estimate, models)
            print(json.dumps(result, indent=2, allow_nan=False))
        return

    local_runtime()
    sources = args.cost_model or ([] if args.plan else ["bytes"])
    need_bytes = any(source != "unit" for source in sources)
    cfg, graph, initial, payload = load_workload(args.asset, with_cost=need_bytes)
    counts = mean_task_bytes(graph, (payload(c) for c in cfg["contexts"])) if need_bytes else None
    output = args.output or args.asset / "searchwork" / "runs" / datetime.now().strftime("schedule-%Y%m%d-%H%M%S-%f")
    evaluator = None

    def evaluate(queues):
        nonlocal evaluator
        if evaluator is None:
            evaluator = plan_evaluator(args, cfg)
        return evaluator(queues)

    best = run_search(graph, initial, counts, cost_candidates(sources), evaluate, output, plan=args.plan)
    print(json.dumps(dict(best=best, output=str(output))))


def plan_evaluator(args, cfg):
    package = f"megakernel_models.{cfg['model']}.hardware.{cfg['hardware']}"
    module_name = package + ".benchmark"
    try:
        benchmark = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        benchmark = None
    if not hasattr(benchmark, "plan_evaluator"):
        module_name = f"megakernel_models.baselines.{cfg['hardware']}.megakernel"
        benchmark = import_module(module_name)
    if not hasattr(benchmark, "plan_evaluator"):
        raise ValueError(f"{module_name} has no candidate evaluator")
    return benchmark.plan_evaluator(args.asset, args.model, cfg)
