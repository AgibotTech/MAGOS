"""Align PM samples with role timing and read archived Nsight reports."""
import csv
import io
import json
import math
import os
import shutil
import sys
from pathlib import Path
import sqlite3
import subprocess
from statistics import median
from tempfile import TemporaryDirectory

PROPOSAL_METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "sass__inst_executed_register_spilling_mem_local_op_read",
    "sass__inst_executed_register_spilling_mem_local_op_write",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "lts__t_sector_hit_rate.pct",
)


def operator_groups(metrics):
    """Index collected counters by mechanism, keeping spill proxies explicit."""
    return {
        "bank_conflict": [k for k in metrics if "bank_conflicts" in k],
        "register_spill": [k for k in metrics if "register_spilling" in k],
        "local_memory": [k for k in metrics if "mem_local" in k and "register_spilling" not in k],
        "global_sectors": [k for k in metrics if "t_sectors_pipe_lsu_mem_global" in k],
        "throttle": [k for k in metrics if "_issue_stalled_" in k and "throttle" in k],
        "other_stalls": [k for k in metrics if "_issue_stalled_" in k and "throttle" not in k],
        "l2_hit": [k for k in metrics if k == "lts__t_sector_hit_rate.pct"],
    }


def select(records, index, source):
    if index is None and len(records) == 1:
        return records[0]
    if index is not None and 0 <= index < len(records):
        return records[index]
    examples = [(i, r["name"][:100]) for i, r in enumerate(records[:8])]
    raise ValueError(f"{source}: {len(records)} matches. Select a zero-based index. First matches: {examples}")


def nsys_launch(path, kernel, index):
    """Filter in launch order and retain device/stream/correlation for inspection."""
    # Public paper archives contain only CUDA kernel records.
    archive = path.with_suffix(".kernels.sqlite")
    if path.suffix == ".nsys-rep" and not path.exists() and archive.is_file():
        path = archive
    if path.suffix == ".nsys-rep":
        with TemporaryDirectory() as temp:
            db = Path(temp) / "trace.sqlite"
            subprocess.run(["nsys", "export", "--type=sqlite", "--output", str(db), str(path)],
                           check=True, stdout=subprocess.DEVNULL)
            return nsys_launch(db, kernel, index)
    source = """FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id=k.demangledName"""
    sql = f"""SELECT n.value, k.deviceId, k.streamId, k.contextId, k.globalPid, k.correlationId, k.start, k.end
              {source} WHERE instr(n.value, ?) > 0 ORDER BY k.start, k.deviceId, k.streamId, k.correlationId"""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        launches = [dict(name=name, device=device, stream=stream, context_id=ctx, process=pid,
                         correlation_id=corr, start_ns=start, duration_us=(end-start)/1000)
                    for name, device, stream, ctx, pid, corr, start, end in db.execute(sql, (kernel,))]
        selected = select(launches, index, "NSYS --launch")
        previous = db.execute(f"""SELECT n.value, k.end, k.start {source}
            WHERE k.deviceId=? AND k.streamId=? AND k.contextId=? AND k.globalPid=? AND k.end<=?
            ORDER BY k.end DESC LIMIT 1""", (selected["device"], selected["stream"], selected["context_id"],
                                              selected["process"], selected["start_ns"])).fetchone()
        selected["preceding_stream_kernel"] = None if previous is None else dict(
            name=previous[0], duration_us=(previous[1]-previous[2])/1000,
            gap_to_selected_us=(selected["start_ns"]-previous[1])/1000)
        return dict(selected, matching_launches=len(launches), ordinal=index if index is not None else 0)
    finally:
        db.close()


def ncu_action(path, kernel, index):
    if path.suffix == ".ncu-rep":
        data = subprocess.check_output(["ncu", "--import", str(path), "--page", "raw",
                                        "--csv", "--print-units", "base"], text=True)
        stream = io.StringIO(data)
    else:
        stream = path.open(newline="")
    with stream:
        reader = csv.reader(stream)
        columns = next((r for r in reader if "Kernel Name" in r and "ID" in r), None)
        if not columns:
            raise ValueError("expected NCU --page raw --csv with a units row")
        unit_row = next(reader, [])
        if len(unit_row) != len(columns):
            raise ValueError("missing or incomplete NCU raw CSV units row")
        units = dict(zip(columns, unit_row))
        actions = []
        for values in reader:
            row = dict(zip(columns, values))
            name = row.get("Kernel Name", "")
            if name and kernel in name:
                actions.append(dict(name=name, id=row["ID"], row=row))
    selected = select(actions, index, "NCU --action")
    row = selected.pop("row")
    scalar = {"dram__bytes.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
              "dram__bytes_op_read.sum", "dram__bytes_op_write.sum", "gpu__time_duration.sum",
              "dram__throughput.avg.pct_of_peak_sustained_elapsed", "launch__registers_per_thread",
              "smsp__warps_eligible.avg.per_cycle_active", "smsp__issue_active.avg.pct_of_peak_sustained_active",
              "smsp__issue_active.avg.pct_of_peak_sustained_elapsed", "lts__t_sector_hit_rate.pct"}
    memory = ("l1tex__data_bank_conflicts_", "l1tex__t_sectors_pipe_lsu_mem_",
              "l1tex__t_requests_pipe_lsu_mem_", "smsp__sass_register_spilling")
    metrics = {}
    for name, raw in row.items():
        counter = name.startswith(memory) and name.endswith(".sum")
        stall = ((name.startswith("smsp__warp_issue_stalled_") and name.endswith("_per_warp_active.pct"))
                 or (name.startswith("smsp__average_warps_issue_stalled_") and name.endswith("_per_issue_active.ratio")))
        if counter or stall or name in scalar or name.startswith("sass__inst_executed_register_spilling"):
            try:
                value = float(raw.replace(",", ""))
            except ValueError:
                continue
            if math.isfinite(value):
                metrics[name] = dict(value=value, unit=units[name])

    def scaled(name, factors):
        entry = metrics.get(name)
        if entry and entry["unit"] in factors:
            return entry["value"] * factors[entry["unit"]]

    sizes = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}
    def dram_bytes(op):
        for prefix in ("dram__bytes_", "dram__bytes_op_"):
            value = scaled(f"{prefix}{op}.sum", sizes)
            if value is not None:
                return value

    read = dram_bytes("read")
    write = dram_bytes("write")
    total = scaled("dram__bytes.sum", sizes)
    if total is None and None not in (read, write):
        total = read + write
    us = scaled("gpu__time_duration.sum", {"ns": .001, "nsecond": .001, "us": 1, "µs": 1,
                                           "usecond": 1, "ms": 1000, "msecond": 1000, "s": 1e6, "second": 1e6})
    rate = total / (us * 1e3) if total is not None and us else None
    def count(entry):
        # NCU --print-units auto scales sector counts independently of requests.
        unit = entry["unit"]
        for prefix, scale in (("", 1), ("K", 1e3), ("M", 1e6), ("G", 1e9)):
            if unit in {prefix + word for word in ("sector", "request")} or unit == prefix:
                return entry["value"] * scale
        return None

    ratios = {}
    for op in ("ld", "st"):
        sectors = metrics.get(f"l1tex__t_sectors_pipe_lsu_mem_global_op_{op}.sum")
        requests = metrics.get(f"l1tex__t_requests_pipe_lsu_mem_global_op_{op}.sum")
        if sectors and requests:
            s, r = count(sectors), count(requests)
            if s is not None and r:
                ratios[op] = s / r
    sm_count = row.get("device__attribute_multiprocessor_count", "")
    return dict(**selected, ordinal=index if index is not None else 0, matching_actions=len(actions),
                device_sm_count=int(sm_count) if sm_count.isdigit() else None,
                device_name=row.get("device__attribute_display_name"),
                dram_read_bytes=read, dram_write_bytes=write, dram_total_bytes=total, duration_us=us,
                dram_GB_s=rate, global_lsu_sectors_per_request=ratios, metrics=metrics,
                operator_metric_groups=operator_groups(metrics))


READ = 'pmsampling:dram__bytes_op_read.sum'
WRITE = 'pmsampling:dram__bytes_op_write.sum'
OPTIONAL = {
    'pmsampling:smsp__warps_eligible.avg.per_cycle_elapsed': 'eligible_warps_per_SMSP',
    'pmsampling:sm__inst_executed_realtime.avg.per_cycle_elapsed': 'executed_IPC_per_SM',
}


def kernel_samples(action):
    """PM timestamps relative to this NCU action, with observed interval support."""
    metrics = action["metrics"]
    def dram(key):
        alternative = key.replace("bytes_op_", "bytes_")
        for name in (key, alternative):
            if name in metrics:
                return metrics[name]
        raise ValueError(f"PM report missing {key} or {alternative}")
    read, write = dram(READ), dram(WRITE)
    timestamps = list(map(int, read["ids"]))
    if read["unit"] != "byte" or write["unit"] != "byte" or timestamps != list(map(int, write["ids"])):
        raise ValueError("DRAM PM counters must share timestamps and byte units")
    if len(timestamps) < 3 or any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("need at least three increasing PM timestamps")

    def workload(kind):
        keys = [k for k in metrics if k.startswith(f'profiler__timestamp_workload_{kind}_')]
        if len(keys) != 1:
            raise ValueError(f'Expected one workload {kind} timestamp for this action')
        return int(metrics[keys[0]]['ids'][0])

    start, end = workload('start'), workload('end')
    optional = {}
    for key, column in OPTIONAL.items():
        if key in metrics:
            metric = metrics[key]
            if [int(t) for t in metric['ids']] != timestamps:
                raise ValueError(f'{key} uses different PM timestamps; do not attach to this sample stream')
            optional[column] = metric
    used = [read, write, *optional.values()]
    if any(len(metric['values']) != len(timestamps) for metric in used):
        raise ValueError('Metric sample values and timestamps differ in length')
    samples = []
    for i in range(1, len(timestamps)-1):
        # Integer subtraction precedes float conversion: origins exceed 2**53.
        before, time, after = [timestamps[j]-start for j in (i-1, i, i+1)]
        duration_ns = (after-before)/2
        rb, wb = float(read['values'][i]), float(write['values'][i])
        if not all(math.isfinite(b) and b >= 0 for b in (rb, wb)):
            raise ValueError("invalid DRAM sample")
        if not 0 <= time <= end-start:
            continue
        row = dict(kernel_sample_us=time/1000, bin_start_us=(before+time)/2000,
                   bin_end_us=(time+after)/2000, support_start_us=before/1000,
                   support_end_us=after/1000, dt_ns=duration_ns, read_bytes=rb, write_bytes=wb,
                   read_TB_s=rb/duration_ns/1000, write_TB_s=wb/duration_ns/1000,
                   total_TB_s=(rb+wb)/duration_ns/1000)
        row.update({column: metric['values'][i] for column, metric in optional.items()})
        samples.append(row)
    spacing = [b-a for a, b in zip(timestamps, timestamps[1:])]
    if not samples:
        raise ValueError("no PM samples inside the selected kernel")
    def aggregate(key):
        return metrics.get(key, {}).get("aggregate")
    details = dict(action_name=action["name"], replay_passes=aggregate("profiler__replayer_passes"),
                   dropped_samples=aggregate("profiler__pmsampler_dropped_samples"),
                   hardware_start_ns=str(start), hardware_end_ns=str(end),
                   sample_spacing_ns=dict(min=min(spacing), median=median(spacing), max=max(spacing)))
    return samples, details


def align_action(action, metadata):
    samples, details = kernel_samples(action)
    if details["replay_passes"] != 1 or details["dropped_samples"] not in (None, 0):
        raise ValueError("joining software events requires a single replay pass and no known dropped samples")
    origin, span = int(metadata["origin_globaltimer_ns"]), float(metadata["span_us"])
    if not math.isfinite(span) or span <= 0:
        raise ValueError("expected a positive CTA span")
    low = int(details["hardware_start_ns"]) - origin
    high = int(details["hardware_end_ns"]) - origin - round(span * 1000)
    if high < low:
        raise ValueError("software span exceeds selected hardware kernel")
    halfwidth = (high-low)/2000
    for row in samples:
        row["software_sample_us"] = row["kernel_sample_us"] - halfwidth
        row["bin_start_us"] -= halfwidth
        row["bin_end_us"] -= halfwidth
        row["support_start_us"] -= 2 * halfwidth
    details.update(software_origin_ns=str(origin), software_span_us=span, clock_halfwidth_us=halfwidth,
                   clock_offset_ns_range=[low, high])
    return samples, details


def report_action(path, index):
    """Read only the counters and timestamps needed for PM alignment."""
    if path.suffix == ".json":
        actions = json.loads(path.read_text())["actions"]
        return select(actions, index, "PM --action")
    from agent.paths import local_runtime
    local_runtime()
    if os.environ.get("NCU_PYTHON_PATH"):
        sys.path.insert(0, os.environ["NCU_PYTHON_PATH"])
    elif ncu := shutil.which("ncu"):
        directory = Path(ncu).resolve().parent
        sys.path.extend(str(p / "extras/python") for p in (directory, directory.parent))
    try:
        import ncu_report
    except ImportError as exc:
        raise RuntimeError("Set NCU_PYTHON_PATH to the Nsight Compute extras/python directory") from exc
    report = ncu_report.load_report(str(path))
    if index is None:
        total = sum(report.range_by_idx(i).num_actions() for i in range(report.num_ranges()))
        if total != 1:
            raise ValueError(f"{total} PM actions; select a zero-based --action")
        index = 0
    if index < 0:
        raise ValueError("PM action must be nonnegative")
    for ri in range(report.num_ranges()):
        scope = report.range_by_idx(ri)
        if index >= scope.num_actions():
            index -= scope.num_actions()
            continue
        action = scope.action_by_idx(index)
        metrics = {}
        for name in action.metric_names():
            if name not in (READ, WRITE, *OPTIONAL, "profiler__replayer_passes") and not name.startswith(
                    ("profiler__timestamp_workload_", "profiler__pmsampler_", "pmsampling:dram__bytes_")):
                continue
            metric = action.metric_by_name(name)
            ids = metric.correlation_ids() if metric.has_correlation_ids() else None
            metrics[name] = dict(unit=metric.unit(), aggregate=metric.value(),
                                 values=[metric.value(i) for i in range(metric.num_instances())],
                                 ids=[ids.value(i) for i in range(ids.num_instances())] if ids else [])
        return dict(name=action.name(), metrics=metrics)
    raise ValueError("action index outside the NCU report")


def aligned_samples(path, index, metadata, window):
    """Select a device-wide bandwidth valley on the software clock."""
    if not {"origin_globaltimer_ns", "span_us"} <= metadata.keys():
        raise ValueError("PM alignment requires timing.pt or CTA origin and span in metadata.json")
    samples, details = align_action(report_action(path, index), metadata)
    start, end = window or (0, details["software_span_us"])
    inside = [r for r in samples if max(0, start) <= r["software_sample_us"] < min(end, details["software_span_us"])]
    if not inside:
        raise ValueError("no PM samples in the selected range")
    # A boundary bin can include time before CTA entry or after the last exit.
    complete = [r for r in inside if 0 <= r["support_start_us"] and r["support_end_us"] <= details["software_span_us"]]
    if not complete:
        raise ValueError("no complete PM sample inside the CTA span")
    low = min(complete, key=lambda r: r["total_TB_s"])
    minimum = dict(sample_us=low["software_sample_us"], total_TB_s=low["total_TB_s"],
                   support_us=[low["support_start_us"], low["support_end_us"]])
    return dict(**details, action_index=index or 0, minimum=minimum, samples=inside,
                boundary_samples=len(inside) - len(complete))
