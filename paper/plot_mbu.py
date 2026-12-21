"""Render published decode MBU and GOS ablation figures."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean

from agent.paths import local_runtime
from megakernel_models import Asset
from megakernel_models.metrics import mbu

ROOT = local_runtime()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


CONTEXTS = (16, 128, 1024, 8192)
ENGINES = (
    ("MAGOS", "results.json", "#12766f"),
    ("vLLM", "baselines/vllm.json", "#4264a9"),
    ("SGLang", "baselines/sglang.json", "#b45b25"),
)
MODELS = {
    "qwen3_06b": "Qwen3-0.6B", "qwen3_17b": "Qwen3-1.7B",
    "qwen3_4b": "Qwen3-4B", "qwen3_8b": "Qwen3-8B",
    "llama32_1b": "Llama 3.2 1B Instruct", "llama32_3b": "Llama 3.2 3B",
    "llama31_8b": "Llama 3.1 8B",
}
RTX_MODELS = {
    "rtx4090d": ("qwen3_06b", "qwen3_17b", "qwen3_4b", "llama32_1b", "llama32_3b"),
    "rtx5090": ("qwen3_06b", "qwen3_4b", "qwen3_8b", "llama32_1b", "llama31_8b"),
}
TITLES = {"rtx4090d": "RTX 4090D · Batch 8", "rtx5090": "RTX 5090 · Batch 8",
          "h100": "H100 · Qwen3.8-27B"}


def measurements(folder, filename, hardware, batch):
    data = json.loads((folder / filename).read_text())
    assert data["batch"] == batch and data["hardware"] == hardware
    rows = data["results"]
    points = {p["context"]: p for p in rows}
    assert set(points) == set(CONTEXTS) and len(rows) == len(CONTEXTS)
    if hardware == "h100":
        accounting = Asset(folder).config["accounting"]
        for context, point in points.items():
            expected = mbu(accounting, context, point["gpu_decode_us"], accounting["bandwidth_gbps"], batch)
            assert isclose(point["mbu"], expected, rel_tol=1e-9)
    return points


def render(hardware, output_dir=None):
    engines = (*ENGINES, ("MPK", "baselines/mpk.json", "#78549b"))
    spacing = .205 if hardware == "h100" else .20
    if hardware == "h100":
        panels = [("qwen3_8_27b", b, f"Batch {b}") for b in (1, 2, 4, 8, 16)]
        filename = "qwen3_8_27b_h100_batch_mbu.png"
    else:
        panels = [(model, 8, MODELS[model]) for model in RTX_MODELS[hardware]]
        filename = f"{hardware}_batch8_mbu.png"
    fig, axes = plt.subplots(1, len(panels), figsize=(22, 5.25), sharey=True)
    fig.subplots_adjust(left=.047, right=.992, top=.76, bottom=.15, wspace=.12)
    ink = "#193240"
    ratios = []
    for axis, (model, batch, title) in zip(axes, panels):
        folder = ROOT / "megakernel_models" / model / "hardware" / hardware / f"batch{batch}"
        axis.set_title(title, fontsize=15, color=ink, pad=12)
        axis.set(ylim=(0, 100), xlim=(-.51, 3.51), yticks=range(0, 101, 20))
        axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        axis.set_xticks(range(4), CONTEXTS)
        axis.grid(axis="y", color="#dae3e9")
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=11, colors="#526a79", pad=6)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#aebec9")
        latency = {}
        for i, (engine, source, color) in enumerate(engines):
            points = measurements(folder, source, hardware, batch)
            latency[engine] = {ctx: p["gpu_decode_us"] for ctx, p in points.items()}
            for j, ctx in enumerate(CONTEXTS):
                x = j + (i - (len(engines) - 1) / 2) * spacing
                value = 100 * points[ctx]["mbu"]
                mark = "†" if hardware in RTX_MODELS and engine == "MPK" and not points[ctx]["numerical_pass"] else ""
                axis.bar(x, value, width=spacing - .011, color=color)
                axis.text(x, value - 1.4, f"{value:.1f}{mark}", color="white",
                          rotation=90, ha="center", va="top", fontsize=8.6)
        ratios.extend(min(latency["vLLM"][c], latency["SGLang"][c]) / latency["MAGOS"][c]
                      for c in CONTEXTS)
    fig.text(.047, .925, f"{TITLES[hardware]} decode MBU", fontsize=25, weight="bold",
             va="center", color=ink)
    fig.legend(handles=[Patch(color=c, label=l) for l, _, c in engines], loc="center right",
               bbox_to_anchor=(.99, .925), ncol=len(engines), frameon=False, fontsize=13, labelcolor=ink)
    if hardware in RTX_MODELS:
        fig.text(.047, .035, "† MPK logits check failed", fontsize=10, color=ink)
    fig.text(.52, .035, "Context length (tokens)", ha="center", fontsize=13, color=ink)
    target_dir = Path(output_dir) if output_dir else ROOT / "paper/figures"
    output = target_dir / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"{hardware} MAGOS throughput gain: {geometric_mean(ratios) - 1:+.2%}")


def render_ablation(output_dir=None):
    folder = ROOT / "megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation"
    groups = {"G": "#1775ad", "O": "#df770d", "S": "#008579", "GO": "#8244ad",
              "GS": "#c54146", "OS": "#777b33", "GOS": "#18252f"}

    def results(path):
        return {r["context"]: r["mbu"] for r in json.loads(path.read_text())["results"]}

    baseline = results(folder.parent / "results.json")
    rounds = range(1, 31)
    series = {}
    for group in groups:
        path = folder / group / "log.jsonl"
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        # Round labels come from the zero-based log index, never the proposal ID.
        if [row["number"] + 1 for row in entries] != list(rounds) or entries[0]["id"] != "start":
            raise ValueError(f"{path}: expected log indices 0–29 starting with the RR baseline")
        series[group] = [baseline] + [
            {m["context"]: m["mbu"] for m in row["measurements"]} for row in entries[1:]
        ]

    target_dir = Path(output_dir) if output_dir else folder / "report"
    target_dir.mkdir(parents=True, exist_ok=True)
    for ctx in (8192,):
        fig, ax = plt.subplots(figsize=(11, 5.8))
        fig.subplots_adjust(left=.075, right=.976, top=.79, bottom=.14)
        for group, color in groups.items():
            values = [100 * row[ctx] for row in series[group]]
            primary = group == "GOS"
            ax.plot(rounds, values, color=color, label=group, ls="-" if primary else "--",
                    lw=2.6 if primary else 1.6)
        ax.set(xlim=(.75, 30.25), ylim=(50, 100), xticks=[1, 5, 10, 15, 20, 25, 30], xlabel="Round")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="y", color="#d8e0e4")
        ax.tick_params(length=0, pad=7, colors="#445766")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aebec9")
        fig.text(.075, .92, "Qwen3.5-4B   /   Decode MBU", fontsize=17, weight="bold", color="#193240")
        fig.text(.976, .92, f"RTX 5090   ·   Batch 1   ·   {ctx:,} tokens", ha="right", fontsize=12, color="#445766")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0, ncol=7,
                  frameon=False, fontsize=11, handlelength=2.6)
        fig.savefig(target_dir / f"mbu_ctx{ctx}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hardware", nargs="?", choices=[*TITLES, "ablation"])
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for rendered PNGs (defaults to paper/figures or ablation/report)")
    args = parser.parse_args()
    if args.hardware == "ablation":
        render_ablation(args.output_dir)
    else:
        for target in ([args.hardware] if args.hardware else TITLES):
            render(target, args.output_dir)
