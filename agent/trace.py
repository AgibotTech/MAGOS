"""Follow measured waits from timing.pt through the DAG, optionally aligned with PM samples."""
from collections import Counter
import csv
import gzip
import heapq
import json
import math
from pathlib import Path

from Megatemplate import timing_schema as tm
from .dag import load_workload
from .log import write_json
from .paths import local_runtime


def rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream)


def number(value):
    if value in ('', None):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite trace timestamp")
    return value


def cta_starts(timings, queues):
    if timings.ndim != 3 or not timings.size(1) or timings.size(2) <= tm.T_EXIT.base or len(queues) != timings.size(0):
        raise ValueError("expected [worker, instruction, timing word] with a slot for the CTA span")
    starts = {}
    for w, (lo, hi) in enumerate(timings[:, 0, :2].tolist()):
        if (lo, hi) != (tm.MISSING, tm.MISSING):
            starts[w] = (lo & 0xffffffff) | ((hi & 0xffffffff) << 32)
        elif queues[w]:
            raise ValueError("missing CTA origin for a nonempty FIFO; collect roles/fine timing")
    if not starts:
        raise ValueError("no CTA origin recorded")
    return starts


def cta_span(timings, queues):
    starts = cta_starts(timings, queues)
    exits = timings[:, 0, tm.T_EXIT.base].tolist()
    if any(exits[w] < 0 for w in starts):
        raise ValueError("CTA exit missing from instrumented launch")
    origin = min(starts.values())
    span = max(start + exits[w] for w, start in starts.items()) - origin
    return dict(origin_globaltimer_ns=str(origin), span_us=span / 1000)


def save_trace(directory, words, timings, queues, context):
    """Save the exact plan and an integer globaltimer origin for this profiled launch."""
    local_runtime()
    import torch

    directory = Path(directory)
    queues = [list(q) for q in queues]
    words, timings = words.cpu(), timings.cpu()
    metadata = cta_span(timings, queues)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(dict(queues=words, timings=timings, plan=queues, context=context,
                    signal_word=tm.T_SIGNAL.base), directory / "timing.pt")
    write_json(directory / "metadata.json", dict(position=context, **metadata))


def load_timing(path):
    local_runtime()
    import torch

    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def template_rows(path, queues, context):
    return timing_rows(load_timing(path), queues, context)


def timing_rows(capture, queues, context):
    if "plan" in capture and capture["plan"] != queues:
        raise ValueError("saved FIFO differs from the selected plan")
    if capture.get("context", context) != context:
        raise ValueError("trace context differs from requested context")
    words, stamps = capture["queues"], capture["timings"]
    if words.ndim != 3 or stamps.ndim != 3 or words.shape[:2] != stamps.shape[:2]:
        raise ValueError("queues and timings must share [worker, slot] dimensions")
    if words.size(0) != len(queues) or stamps.size(2) <= tm.T_EXIT.base:
        raise ValueError("trace worker count or timing width does not match")
    active = [(w, q) for w, q in enumerate(queues) if q]
    if not active:
        return
    if any(len(q) > words.size(1) for _, q in active):
        raise ValueError("queue is shorter than the plan")
    starts = cta_starts(stamps, queues)
    origin = min(starts.values())
    fields = {"controller_begin_us": tm.T_CTRL.base, "controller_publish_us": tm.T_CTRL.at(1),
              "dep_wait_begin_us": tm.T_DEP_WAIT.base, "dep_ready_us": tm.T_DEP_WAIT.at(1),
              "dependent_loader_enter_us": tm.T_LOADER.base, "dependent_loader_exit_us": tm.T_LOADER.at(1),
              "nondependent_loader_enter_us": tm.T_LAUNCHER.base, "nondependent_loader_exit_us": tm.T_LAUNCHER.at(1),
              "storer_enter_us": tm.T_STORER.base, "storer_exit_us": tm.T_STORER.at(1)}
    if capture.get("signal_word") == tm.T_SIGNAL.base and stamps.size(2) > tm.T_SIGNAL.base:
        fields["signal_publish_us"] = tm.T_SIGNAL.base
    if stamps.size(2) >= tm.required_words(1):
        fields.update(consumer_warp0_enter_us=tm.T_CONSUMER.base, consumer_warp0_exit_us=tm.T_CONSUMER.at(1))
    width = max(fields.values()) + 1
    if any(words[w, len(q):, 0].count_nonzero().item() for w, q in enumerate(queues)):
        raise ValueError("trace has instructions beyond the selected FIFO")
    for worker, queue in active:
        opcodes = words[worker, :len(queue), 0].tolist()
        events = stamps[worker, :len(queue), :width].tolist()
        for pos, (task, opcode, values) in enumerate(zip(queue, opcodes, events)):
            yield dict(instruction_id=task, worker=worker, queue_index=pos, opcode=opcode,
                       **{k: (starts[worker] - origin + values[i]) / 1000
                          for k, i in fields.items() if values[i] != tm.MISSING})


def read_profile(path, queues, context, align):
    meta = {}
    if path.is_dir():
        sidecar = path / "metadata.json"
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text())
        path = next((path / name for name in ("timing.pt", "instructions.csv.gz", "instructions.csv")
                     if (path / name).is_file()), None)
        if path is None:
            raise ValueError("trace directory needs timing.pt or instructions.csv[.gz]")
    if context is None:
        context = meta.get("position")
    if meta.get("position", context) != context:
        raise ValueError("trace context differs from requested context")
    if path.suffix == ".pt":
        capture = load_timing(path)
        if context is None:
            context = capture.get("context")
        if align:
            actual = cta_span(capture["timings"], queues)
            if (int(meta.get("origin_globaltimer_ns", actual["origin_globaltimer_ns"])) != int(actual["origin_globaltimer_ns"])
                    or float(meta.get("span_us", actual["span_us"])) != actual["span_us"]):
                raise ValueError("metadata does not match the recorded CTA span")
            meta = actual
        source = timing_rows(capture, queues, context)
    else:
        source = rows(path)
    if type(context) is not int or context < 0:
        raise ValueError("supply a nonnegative --context for captures without a recorded context")
    return context, source, meta


def summarize(path, graph, queues, context=None, window=None, task_id=None, *, pm=None, action=None):
    def interval(row, begin, end):
        a, b = number(row.get(begin)), number(row.get(end))
        if a is None or b is None:
            return 0.
        if b < a:
            raise ValueError(f"reversed trace interval {begin}..{end}")
        return round(max(0., min(b, high) - max(a, low)), 9)

    path = Path(path)
    context, source, metadata = read_profile(path, queues, context, pm is not None)
    if window and (not all(map(math.isfinite, window)) or window[0] >= window[1]):
        raise ValueError("expected a finite increasing window in microseconds")
    if action is not None and pm is None:
        raise ValueError("--action needs --pm")
    alignment = None
    if pm is not None:
        from .nsight import aligned_samples
        alignment = aligned_samples(pm, action, metadata, window)
        window = window or alignment["minimum"]["support_us"]
    low, high = window or (-float("inf"), float("inf"))
    tasks = {}
    for row in source:
        task = int(row["instruction_id"])
        if task < 0:  # padding in legacy exports
            continue
        w, pos = int(row["worker"]), int(row["queue_index"])
        if (task >= len(graph) or task in tasks or not 0 <= w < len(queues) or not 0 <= pos < len(queues[w])
                or queues[w][pos] != task or int(row["opcode"]) != graph.tasks[task].opcode):
            raise ValueError(f"trace does not match DAG/plan at worker {w}, slot {pos}, task {task}")
        tasks[task] = row

    def location(task):
        row = tasks[task]
        w, pos = int(row["worker"]), int(row["queue_index"])
        return dict(task=task, opcode=int(row["opcode"]), worker=w, queue_index=pos,
                    physical_sm=int(row["physical_sm"]) if row.get("physical_sm") not in (None, "") else None,
                    fifo_predecessor=queues[w][pos-1] if pos else None)

    phases = {"dependency": ("dep_wait_begin_us", "dep_ready_us"),
              "controller": ("controller_begin_us", "controller_publish_us"),
              "dependent_loader": ("dependent_loader_enter_us", "dependent_loader_exit_us"),
              "nondependent_loader": ("nondependent_loader_enter_us", "nondependent_loader_exit_us"),
              "storer": ("storer_enter_us", "storer_exit_us"),
              "consumer": ("consumer_enter_min_us", "consumer_exit_max_us"),
              "consumer_warp0": ("consumer_warp0_enter_us", "consumer_warp0_exit_us")}
    longest = {}
    focus = task_id
    for phase, (a, b) in phases.items():
        spans = ((interval(row, a, b), t) for t, row in tasks.items()
                 if phase != "dependency" or graph.parents[t])
        top = heapq.nlargest(5, spans)
        if focus in tasks and all(t != focus for _, t in top) and (phase != "dependency" or graph.parents[focus]):
            top.append((interval(tasks[focus], a, b), focus))
        longest[phase] = [dict(**location(t), begin_us=number(tasks[t][a]), end_us=number(tasks[t][b]), overlap_us=d)
                          for d, t in top if d > 0]
    # A group of consumers often shares hundreds of parents. Join each set once.
    publications = []
    for parents in graph.parent_sets:
        observed = [(stamp, t) for t in parents
                    if (stamp := number(tasks.get(t, {}).get("signal_publish_us"))) is not None]
        publications.append((len(observed), heapq.nlargest(3, observed)))

    def inputs(t):
        return publications[graph.parent_ids[t]]

    def explain(t):
        count, latest = inputs(t)
        row = tasks[t]
        begin, end = number(row.get("dep_wait_begin_us")), number(row.get("dep_ready_us"))
        if begin is None or end is None:
            return "unobserved"
        if not graph.parents[t] or count < len(graph.parents[t]):
            return "incomplete"
        last = latest[0][0]
        if last <= begin:
            return "already_published"
        if last > end:
            return "after_ready"
        if len(latest) > 1 and last == latest[1][0]:
            return "tied"
        return "unique_latest"

    def describe(t):
        count, latest = inputs(t)
        row = tasks[t]
        return dict(**location(t), parent_count=len(graph.parents[t]), observed_parent_signals=count,
                    latest_observed_publishers=[dict(**location(p), signal_us=at) for at, p in latest],
                    attribution=explain(t), wait_begin_us=number(row.get("dep_wait_begin_us")),
                    ready_us=number(row.get("dep_ready_us")), signal_us=number(row.get("signal_publish_us")))

    for wait in longest["dependency"]:
        wait.update(describe(wait["task"]))

    reasons, fanout, exposure = Counter(), Counter(), Counter()
    examples = {}
    for t, row in tasks.items():
        if not graph.parents[t] or not interval(row, *phases["dependency"]):
            continue
        reason = explain(t)
        reasons[reason] += 1
        if reason != "unique_latest":
            continue
        signal, parent = inputs(t)[1][0]
        # Sum only the observed part before publication, never the wake-up lag.
        span = min(high, signal) - max(low, number(row["dep_wait_begin_us"]))
        if span > 0:
            exposure[parent] += span
            fanout[parent] += 1
            examples[parent] = max(examples.get(parent, (0., -1)), (span, t))

    blockers = []
    for parent, total in exposure.most_common(8):
        count, latest = inputs(parent)
        publish = number(tasks[parent].get("controller_publish_us"))
        gap = None
        if latest and count == len(graph.parents[parent]) and publish is not None:
            gap = round(max(0., publish - latest[0][0]), 9)
        blockers.append(dict(**location(parent), signal_us=number(tasks[parent]["signal_publish_us"]),
                             waiter_us=round(total, 9), waiters=fanout[parent], example_waiter=examples[parent][1],
                             inputs_ready_before_dispatch_us=gap))

    if task_id is not None and task_id not in tasks:
        raise ValueError(f"task {task_id} not found in trace")
    if task_id is None:
        if blockers:
            task_id = blockers[0]["example_waiter"]
        elif longest["dependency"]:
            task_id = longest["dependency"][0]["task"]
    chain = []
    while task_id is not None:
        node = describe(task_id)
        chain.append(node)
        if node["attribution"] != "unique_latest" or len(chain) >= len(tasks):
            break
        task_id = node["latest_observed_publishers"][0]["task"]
    blocking = dict(focus_task=focus, waits=sum(reasons.values()), attribution=dict(reasons), blockers=blockers, chain=chain)
    page_waits = []
    if path.is_dir():
        pages = path / "pages.csv.gz"
        if not pages.exists():
            pages = path / "pages.csv"
        if pages.exists():
            def waits():
                for row in rows(pages):
                    task = int(row["instruction_id"])
                    if task < 0:
                        continue
                    if task not in tasks:
                        raise ValueError(f"page trace references unknown task {task}")
                    duration = interval(row, "wait_begin_us", "ready_us")
                    if duration:
                        yield dict(**location(task), role=row["role"], physical_page=int(row["physical_page"]),
                                   logical_page=int(row["logical_page"]), overlap_us=duration)
            page_waits = heapq.nlargest(5, waits(), key=lambda r: r["overlap_us"])
            # Only follow pages selected above. A missing release on the latest
            # observed owner must never be replaced by an older timestamp.
            targets = {}
            for wait in page_waits:
                targets.setdefault((wait["worker"], wait["physical_page"]), []).append(wait)
                wait.update(previous_observed_task=None, previous_queue_index=-1, previous_release_end_us=None)
            for row in rows(pages) if targets else ():
                task = int(row["instruction_id"])
                if task < 0:
                    continue
                owner = tasks[task]
                pos = int(owner["queue_index"])
                for wait in targets.get((int(owner["worker"]), int(row["physical_page"])), ()):
                    if wait["previous_queue_index"] <= pos < wait["queue_index"]:
                        if pos > wait["previous_queue_index"]:
                            wait.update(previous_observed_task=task, previous_queue_index=pos, previous_release_end_us=None)
                        end = number(row.get("release_end_us"))
                        if end is not None:
                            old = wait["previous_release_end_us"]
                            wait["previous_release_end_us"] = end if old is None else max(end, old)
    return dict(context=context, pm=alignment, observed_tasks=len(tasks), dag_tasks=len(graph), window_us=window, dag=blocking,
                longest_observed_role_intervals=longest, longest_observed_page_waits=page_waits)


def arguments(parser):
    parser.add_argument("--asset", required=True, type=Path, help="model/hardware/batch directory")
    parser.add_argument("--profile", required=True, type=Path, help="timing.pt or a trace directory")
    parser.add_argument("--plan", type=Path, help="actual queues if different from the published plan")
    parser.add_argument("--context", type=int, help="check or supply the capture context")
    parser.add_argument("--task", type=int, help="start from this task instead of the largest observed blocker")
    parser.add_argument("--window", nargs=2, type=float, metavar=("START_US", "END_US"))
    parser.add_argument("--pm", type=Path, help="same-launch PM report or action JSON, single replay pass")
    parser.add_argument("--action", type=int, help="zero-based action in a multi-action PM report")
    parser.add_argument("--out", type=Path, help="full JSON report, use - for stdout")


def run(args):
    cfg, graph, queues, _ = load_workload(args.asset, plan=args.plan, with_cost=False)
    trace = summarize(args.profile, graph, queues, args.context, args.window, args.task, pm=args.pm, action=args.action)
    report = dict(model=cfg["model"], hardware=cfg["hardware"], batch=cfg["batch"],
                  context=trace.pop("context"), trace=trace)
    if args.out:
        if str(args.out) == "-":
            print(json.dumps(report, allow_nan=False))
            return
        write_json(args.out, report)
    dag = trace["dag"]
    print(f"{cfg['model']} / {cfg['hardware']} / batch {cfg['batch']} / context {report['context']}")
    print(f"{trace['observed_tasks']}/{len(graph)} tasks, {dag['waits']} waits  {dag['attribution']}")
    if trace["pm"]:
        pm = trace["pm"]
        print(f"Device DRAM minimum {pm['minimum']['total_TB_s']:.4f} TB/s, "
              f"clock uncertainty ±{pm['clock_halfwidth_us']:.3f} us")
    if trace["window_us"]:
        print(f"Window {trace['window_us']} us")
    for node in dag["chain"]:
        begin, end = node["wait_begin_us"], node["ready_us"]
        wait = "" if None in (begin, end) else f" wait {end-begin:.3f} us [{begin}, {end}]"
        signal = "" if node["signal_us"] is None else f"  signal {node['signal_us']} us"
        print(f"Task {node['task']} op {node['opcode']} worker {node['worker']}[{node['queue_index']}]"
              f"{wait}  {node['attribution']}{signal}")
    for b in dag["blockers"][:3]:
        print(f"Publisher {b['task']}  {b['waiters']} waiters  {b['waiter_us']:.3f} summed waiter-us")
    roles = {**trace["longest_observed_role_intervals"], "page": trace["longest_observed_page_waits"]}
    for role, rows in roles.items():
        if rows:
            print(f"{role}  task {rows[0]['task']}  {rows[0]['overlap_us']:.3f} us")
