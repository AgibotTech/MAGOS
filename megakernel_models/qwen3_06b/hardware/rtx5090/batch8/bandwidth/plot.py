"""Plot independent graph-wide PM captures on a shared, decode-relative time axis."""
import csv
import json
from pathlib import Path

from agent.paths import local_runtime
from agent.nsight import READ, WRITE, report_action

local_runtime()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

RUN = Path(__file__).resolve().parent
ENGINES = {"megakernel": ("Megakernel", "#155f97"), "sglang": ("SGLang", "#aa4a1d")}
WIDTH_NS = 12_000


def load_profile(engine):
    action = report_action(RUN / f"{engine}-pm.ncu-rep", None)
    assert action["name"] == "graph"
    metrics = action["metrics"]
    assert metrics["profiler__replayer_passes"]["aggregate"] == 1
    for key in ("profiler__pmsampler_dropped_samples", "profiler__pmsampler_merged_samples"):
        if key in metrics:
            assert metrics[key]["aggregate"] == 0
    starts = metrics["profiler__timestamp_workload_start_0"]
    ends = metrics["profiler__timestamp_workload_end_0"]
    assert len(starts["ids"]) == len(ends["ids"]) > 0
    # NCU reports per-node timestamps within a single graph action.
    origin, finish = int(min(starts["ids"])), int(max(ends["ids"]))
    span = finish - origin
    read, write = metrics[READ], metrics[WRITE]
    assert read["ids"] == write["ids"] and read["unit"] == write["unit"] == "byte"
    # Subtract as integers, then calculate midpoint supports as in agent.nsight.
    t = np.array([int(x) - origin for x in read["ids"]], dtype=np.int64)
    assert len(t) >= 3 and np.all(np.diff(t) > 0)
    mid = (t[:-1] + t[1:]) / 2
    assert mid[0] <= 0 < span <= mid[-1]
    left, right = mid[:-1], mid[1:]
    select = (right > 0) & (left < span)
    rate = np.array([read["values"], write["values"]], dtype=float).T[1:-1]
    assert len(rate) == len(left) and np.all(np.isfinite(rate)) and np.all(rate >= 0)
    rate /= (right - left)[:, None]  # byte/ns == GB/s
    edges = np.clip(np.r_[left[select], right[select][-1]], 0, span)
    rate = rate[select]
    widths = np.diff(edges)
    assert np.all(widths > 0) and widths.sum() == span
    cumulative = np.vstack([np.zeros(2), np.cumsum(rate * widths[:, None], axis=0)])
    bins = np.r_[np.arange(0, span, WIDTH_NS), span]
    interp = np.column_stack([np.interp(bins, edges, col) for col in cumulative.T])
    rebin = np.diff(interp, axis=0) / np.diff(bins)[:, None]
    assert np.allclose((rebin * np.diff(bins)[:, None]).sum(0), cumulative[-1])

    def capture_log(mode):
        for line in (RUN / f"{engine}-{mode}.log").read_text().splitlines():
            if line.startswith('{"engine":'):
                return json.loads(line)
        raise ValueError(f"Missing capture validation in {engine}-{mode}.log")

    plain = capture_log("plain")
    summary = dict(graph_nodes_with_timestamps=len(starts["ids"]), pm_replay_passes=1,
                   graph_span_us=span / 1000, pm_spacing_median_us=np.median(np.diff(t)) / 1000,
                   first_node_ns=str(origin), last_node_ns=str(finish), pm_bins=len(rate),
                   graph_read_GB=cumulative[-1, 0] / 1e9, graph_write_GB=cumulative[-1, 1] / 1e9,
                   graph_mean_GB_s=cumulative[-1].sum() / span,
                   unprofiled_event_median_us=plain["events_median_us"],
                   unprofiled_samples=len(plain["events_us"]), logits=capture_log("pm")["hf_logits"])
    # Independent global counters provide a cross-check on the PM integral.
    import ncu_report
    report = ncu_report.load_report(str(RUN / f"{engine}-totals.ncu-rep"))
    assert report.num_ranges() == 1 and report.range_by_idx(0).num_actions() == 1
    totals = report.range_by_idx(0).action_by_idx(0)
    assert totals.name() == "graph"
    for field, name in (("read", "dram__bytes_op_read.sum"), ("write", "dram__bytes_op_write.sum"),
                        ("total", "dram__bytes.sum")):
        metric = totals.metric_by_name(name)
        assert metric.unit() == "byte"
        summary[f"independent_{field}_GB"] = metric.value() / 1e9
    summary["pm_vs_independent_total_pct"] = 100 * ((cumulative[-1].sum() / 1e9) /
                                                      summary["independent_total_GB"] - 1)
    return (edges / 1000, rate), (bins / 1000, rebin), summary


def main():
    profiles = {engine: load_profile(engine) for engine in ENGINES}
    for index, filename in enumerate(("dram_samples.csv", "dram_12us.csv")):
        with (RUN / filename).open("w", newline="") as outfile:
            writer = csv.writer(outfile, lineterminator="\n")
            writer.writerow(["engine", "start_us", "end_us", "read_GB_s", "write_GB_s", "total_GB_s"])
            for engine, profile in profiles.items():
                edges, rates = profile[index]
                for lo, hi, (read, write) in zip(edges[:-1], edges[1:], rates, strict=True):
                    writer.writerow([engine, lo, hi, read, write, read + write])
    summary = {engine: p[2] for engine, p in profiles.items()}
    (RUN / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(10.7, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.97, top=.82, bottom=.17, hspace=.36)
    fig.suptitle("DRAM bandwidth during one decode step", x=.11, y=.965, ha="left",
                 fontsize=19, fontweight="bold", color="#142a39")
    fig.text(.11, .889, "Qwen3-0.6B   /   RTX 5090   /   batch 8   /   128 cached tokens per request",
             color="#42586a", fontsize=11)
    max_time = max(data["graph_span_us"] for data in summary.values())
    ymax = max(p[0][1].sum(1).max() / 1000 for p in profiles.values())
    for ax, (engine, (label, color)) in zip(axes, ENGINES.items()):
        raw, binned, info = profiles[engine]
        for (edges, rate), alpha, linewidth in [(raw, .27, .8), (binned, 1., 1.55)]:
            ax.stairs(rate.sum(1) / 1000, edges, baseline=None, color=color, alpha=alpha, lw=linewidth)
        mean = info["graph_mean_GB_s"] / 1000
        ax.hlines(mean, 0, edges[-1], color="#354554", ls=(0, (4, 3)), lw=.9)
        ax.axvline(edges[-1], lw=.8, ls=":", color=color)
        ax.set_title(label, loc="left", fontsize=13, fontweight="bold", color=color)
        ax.set_title(f'{edges[-1]:,.1f} µs   ·   mean {mean:.3f} TB/s', loc="right", fontsize=10)
        ax.set(xlim=(0, np.ceil(max_time / 100) * 100), ylim=(0, max(2., np.ceil(ymax * 2) / 2)))
        ax.yaxis.set_major_locator(MultipleLocator(.5))
        ax.xaxis.set_major_locator(MultipleLocator(100))
        ax.grid(axis="both", color="#dde4e8", lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9aa8b1")
    fig.supylabel("DRAM read + write (TB/s)", x=.025, fontsize=11)
    axes[-1].set_xlabel("Time from first GPU node (µs)", labelpad=7)
    fig.text(.11, .042, "Light line: native PM samples    ·    Dark line: 12 µs bins    ·    Dashed line: time-weighted step mean",
             fontsize=9, color="#42586a")
    for ext in ("png", "pdf"):
        fig.savefig(RUN / f"dram_comparison.{ext}", dpi=200)
    print(json.dumps({k: {f: v for f,v in val.items() if f != "logits"} for k,val in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
