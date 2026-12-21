# Qwen3-0.6B · RTX 5090 · DRAM bandwidth

## Batch 8 · 128 cached tokens per request

MAGOS sustains **50.3% higher average DRAM bandwidth** than SGLang during one decode step. Both engines transfer about 1.33 GB and approach 1.7 TB/s near the end of the step. MAGOS moves more data per second in the earlier phases.

![DRAM read and write bandwidth during one decode step for MAGOS and SGLang](dram_comparison.png)

| Engine | Graph span (µs) | Mean read + write (GB/s) | Read (GB) | Write (GB) | Unprofiled latency (µs) |
|---|---:|---:|---:|---:|---:|
| [MAGOS](../results.json) | 985.024 | 1,350.76 | 1.315817 | 0.015225 | 975.52 |
| [SGLang 0.5.18 / FlashInfer](../baselines/sglang.json) | 1,477.536 | 898.56 | 1.311937 | 0.017276 | 1,438.37 |

[PDF](dram_comparison.pdf) · [Sample intervals](dram_samples.csv) · [12 µs averages](dram_12us.csv) · [Measurements and logits](summary.json)

## Measurement

Both engines use the same [fixed inputs](../baselines/inputs.json), BF16 weights and KV cache. We profile one warmed-up CUDA Graph replay through full-vocabulary logits for all eight requests. NVIDIA Nsight Compute 2026.2.1 measures device-wide DRAM reads and writes in a single pass. The graph span includes the gaps between GPU nodes, from the first node to the last (4 nodes for MAGOS and 368 for SGLang).

Light lines show the sampled bandwidth at a median interval of 3.008 µs. We use midpoints between samples as interval boundaries and weight each interval by its overlap with the decode step. Dark lines show 12 µs averages, with the last window ending at graph completion. Dashed lines show the time-weighted mean. Integrated traffic was 0.039% below the independent whole-graph counters for MAGOS and 0.118% below for SGLang.

The latency column reports the median of 31 CUDA event samples in separate, unprofiled runs. Both engines produced finite logits and matched the Hugging Face top-1 token on all eight requests. The maximum absolute error and worst per-request RMSE were 0.280184 and 0.052884 for MAGOS, and 1.0 and 0.233935 for SGLang. SGLang's minimum cosine similarity was 0.998640, below the 0.999 threshold in the [batch-8 comparison](../../README.md#batch-8).

## Reproduction

Run from the repository root on an RTX 5090 with the [benchmark prerequisites](../../README.md#reproduction), `ncu` on `PATH`, and access to GPU performance counters. If Python cannot find `ncu_report`, set `NCU_PYTHON_PATH` to the Nsight Compute `extras/python` directory.

```bash
pip install -e ".[plot]"
magos download qwen3_06b
envs/setup.sh rtx5090 megakernel
envs/setup.sh rtx5090 sglang

dir=megakernel_models/qwen3_06b/hardware/rtx5090/batch8/bandwidth
for engine in megakernel sglang; do
    for mode in plain pm aggregate; do
        bash "$dir/collect.sh" "$engine" "$mode"
    done
done
PYTHONPATH=. python "$dir/plot.py"
```

The [capture script](collect.sh) collects unprofiled timings (`plain`), bandwidth samples (`pm`), and independent traffic totals (`aggregate`). The repository includes the logs and derived data. Regenerate both `*-pm.ncu-rep` and `*-totals.ncu-rep` for each engine before running the [plot script](plot.py). These commands write to the report directory and replace its logs, CSV files, summary, and figures.
