# Llama 3.2 1B Instruct · H100 SXM

## Batch 1

At 8,192 tokens, MAGOS takes **0.968 ms** per decode step (**84.45% logical MBU**), a **4.71×** speedup over Hazy (4.561 ms) on the same H100 SXM (80 GB).

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**. Both engines use BF16 weights and KV cache, full CUDA Graph replay, and one schedule per engine across all four context lengths.

| Engine | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| [MAGOS](batch1/results.json) | 0.873 / 84.44% | 0.873 / 84.57% | 0.876 / 85.31% | 0.968 / 84.45% |
| [Hazy](batch1/results.json) | 0.924 / 79.79% | 0.982 / 75.20% | 1.372 / 54.45% | 4.561 / 17.92% |

The [same-GPU results](batch1/results.json) record MAGOS under `results` and Hazy under `hazy_same_gpu.cases`. Each engine ran in two independent processes with 25 warmups and three rounds of 31 replays per process. We take the median within each round, across rounds, and then across processes. Timing includes embedding lookup, hidden-state copy, barrier reset, and all 128,256 logits.

In a [separate two-step check](batch1/report/megakernel.md#numerics-and-multi-step-state), MAGOS passed all 512 steps against Hugging Face. Hazy failed per-layer V checks on 12 steps. All five MAGOS–Hazy V mismatches were among those 12 steps. Both engines matched the reference top-1 token at every step.

[Timing and KV checks](batch1/report/megakernel.md)

[Configuration](batch1/config.yaml) · [Task graph](batch1/dag.json.xz) · [Schedule](batch1/plan.json) · [Fixed inputs](batch1/baselines/inputs.json) · [Reference logits](batch1/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root on an idle H100 SXM. The [reference environment](../../../../envs/reproduction.toml) uses NVIDIA PyTorch 25.06 with Python 3.12, PyTorch 2.8.0a0, and CUDA 12.9. Obtain access to Llama 3.2 1B Instruct on Hugging Face and authenticate with `hf auth login` or `HF_TOKEN`. To reuse a local checkpoint, set `$MAGOS_MODEL_DIR` or pass `--model <path>` and skip the download.

```bash
python3.12 -m pip install -e . uv==0.11.16
bash envs/setup.sh h100 megakernel
magos download llama32_1b

asset=megakernel_models/llama32_1b/hardware/h100/batch1
CUDA_VISIBLE_DEVICES=0 magos benchmark "$asset" megakernel
```

To run the original Hazy CUDA kernel and its CuTe port, install `make` and Python development headers. The setup script uses Transformers 4.48.3 and CuTe DSL 4.8.0, builds for `sm_90a`, and places the compiled kernel in `build/h100/hazy/`.

```bash
git submodule update --init --recursive -- third_party/hazy
bash envs/setup.sh h100 hazy
asset=megakernel_models/llama32_1b/hardware/h100/batch1
CUDA_VISIBLE_DEVICES=0 magos benchmark "$asset" hazy
CUDA_VISIBLE_DEVICES=0 magos benchmark "$asset" hazy-port
```

Each run writes `results.json`, `run-1.json`, and `run-2.json` under `build/runs/h100/llama32_1b/batch1/<engine>/`. Use `--output <dir>` to choose a destination or `--exclusive-gpu` to wait for exclusive access and monitor GPU use during timing. The wrapper `"$asset/run.sh" megakernel` is equivalent to `magos benchmark "$asset" megakernel`.

<details>
<summary>Verify two-step decoding and per-layer KV updates</summary>

The first command checks that the CuTe port reproduces Hazy's instruction stream and compares logits and KV writes over two steps. Add `--backend megakernel` to compare MAGOS against Hazy. The second command checks MAGOS against Hugging Face BF16 SDPA using 64 two-step trials per context, or 512 steps in total.

```bash
asset=megakernel_models/llama32_1b/hardware/h100/batch1
model=$(magos download llama32_1b)  # Or use a local checkpoint directory.
py=envs/h100/hazy/.venv/bin/python
module=megakernel_models.llama32_1b.hardware.h100.batch1.verify
CUDA_VISIBLE_DEVICES=0 CUTE_DSL_ARCH=sm_90a "$py" -m "$module" \
  --asset "$asset" --model "$model" --output build/hazy-port-state.json
CUDA_VISIBLE_DEVICES=0 CUTE_DSL_ARCH=sm_90a "$py" -m "$module" \
  --asset "$asset" --model "$model" --backend megakernel \
  --reference hf --repeats 64 --output build/llama32-1b-hf-state.json
```

Both implementations use the same second token and read their own first-step KV writes. The [verification runner](batch1/verify.py) saves the measurements before exiting nonzero on a failed check.

</details>

## Implementation

### Tuned Megakernel

MAGOS schedules 9,348 tasks on 132 worker FIFOs with 12 attention partitions per KV head. Each worker uses eight consumer warps, four management warps, and three rotating 64 KiB pages. DOWN tasks run in K-split order `1, 0, 3, 2` and prefetch the first 64 KiB weight tile on splits 2 and 3. O and DOWN accumulate into an FP32 residual buffer. Completion order affects rounding, and six of eight consecutive replay pairs differed bitwise in the [timing runs](batch1/results.json).

[Logical MBU](../../../metrics.py) uses 2,471,493,632 bytes of matrix weights, 32,768 bytes per history token, and 4,096 bytes for the input embedding row, divided by measured time and 3,352.3 GB/s. The kernel-only measurements below exclude the embedding row.

### Original Template Port and Same-GPU Re-Benchmark

<details>
<summary>Separate paired run of the original Hazy schedule and its CuTe port</summary>

The [original port](batch1/hazy) and Hazy CUDA both use the upstream round-robin schedule with 8,644 tasks, 132 FIFOs, and one attention partition per KV head. These measurements use a separate Hazy run from the tuned MAGOS comparison above. Each cell reports latency (ms) / logical MBU (%).

| Engine and scope | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| Hazy · full decode | 0.926 / 79.65% | 0.983 / 75.12% | 1.373 / 54.43% | 4.558 / 17.93% |
| CuTe port · full decode | 0.971 / 75.94% | 1.022 / 72.29% | 1.399 / 53.41% | 4.496 / 18.18% |
| Hazy · kernel only | 0.924 / 79.82% | 0.976 / 75.70% | 1.373 / 54.44% | 4.558 / 17.93% |
| CuTe port · kernel only | 0.967 / 76.27% | 1.016 / 72.69% | 1.393 / 53.65% | 4.491 / 18.20% |

All eight port checks produced finite logits with maximum absolute error 0.1875 and maximum RMSE 0.04270. Both implementations accumulate BF16 residuals in completion order, which can cause bitwise replay differences. The two-step check preserved earlier KV entries.

[Original task graph](batch1/hazy/dag.json.xz) · [Original schedule](batch1/hazy/plan.json) · [Timings, errors, and state comparison](batch1/hazy/results.json)

</details>

### Historical Hazy Baseline

<details>
<summary>Archived measurements and checkpoint provenance</summary>

The [archived Hazy run](batch1/baselines/hazy.json) used CuTe DSL 4.6.2. Its `weight_source` field records the checkpoint and revision. Each cell reports latency (ms) / logical MBU (%).

| Scope | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| Full decode | 0.951 / 77.50% | 0.976 / 75.64% | 1.364 / 54.77% | 4.528 / 18.05% |
| Kernel only | 0.924 / 79.80% | 0.969 / 76.18% | 1.357 / 55.08% | 4.523 / 18.07% |

All eight logit sets were finite with maximum absolute error 0.4375 and maximum RMSE 0.08149.

</details>

### Model Conventions

Llama 3.2 1B Instruct uses 64-dimensional attention heads, 32 query heads sharing eight KV heads, tied embedding and LM head weights, and Llama 3 RoPE with a scaling factor of 32. The model omits per-head QK normalization.
