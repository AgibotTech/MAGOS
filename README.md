# MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules

<p align="center">
  <a href="https://arxiv.org/abs/2612.36795"><img src="https://img.shields.io/badge/arXiv-2612.36795-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2612.36795"></a>&nbsp;<a href="https://arxiv.org/pdf/2612.36795"><img src="https://img.shields.io/badge/Paper-PDF-2563EB" alt="Paper PDF"></a>&nbsp;<a href="https://github.com/AgibotTech/MAGOS"><img src="https://img.shields.io/badge/GitHub-181717?logo=github&amp;logoColor=white" alt="GitHub"></a>
</p>

![MAGOS uses GPU traces and a skill library to optimize the task graph, operators, and schedule, then checks output accuracy and latency.](paper/figures/gos_overview.png)

MAGOS builds and tunes GPU megakernels for single-step LLM decoding. The agent uses GPU traces to locate stalls, revises the **task graph (G)**, **operators (O)**, or **schedule (S)**, then measures latency and checks logits against a Hugging Face reference.

The release covers [17 targets across 9 models](megakernel_models/README.md#target-matrix). Each target fixes the model, GPU, and batch size. MAGOS uses one plan for all four context lengths (16, 128, 1,024, and 8,192 tokens).

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Model guide](megakernel_models/README.md)

## Benchmarks

We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. [Logical memory bandwidth utilization (MBU)](megakernel_models/metrics.py) expresses the useful bandwidth for weights, KV history, and input embeddings as a percentage of nominal GPU bandwidth.

| GPU | Models | Batch sizes | MAGOS MBU | Throughput gain | Speedup vs. MPK |
|---|---:|---|---:|---:|---:|
| RTX 4090D (24 GB) | 5 | 8 | **75.15%–92.39%** | +5.74% | 1.147× |
| RTX 5090 (32 GB) | 5 | 8 | **74.71%–93.20%** | +11.88% | 1.197× |
| H100 SXM (80 GB) | 1 | 1, 2, 4, 8, 16 | **78.51%–88.68%** | +7.00% | 1.488× |

For **vLLM** and **SGLang**, we tested attention backends (FlashAttention, FlashInfer, and Triton), `torch.compile` on and off, and CUDA Graph settings. For each engine and target, we chose the lowest geometric mean latency across all four context lengths. **Every selected configuration uses full CUDA Graph replay.**

Each GPU covers 20 points (5 targets × 4 context lengths). We report geometric mean speedups over the **faster of vLLM and SGLang at each point** (as a percentage gain) and Mirage Persistent Kernel (MPK). All timings are included, with numerical checks in the linked results tables.

### RTX 4090D

MAGOS achieves **75.15%–92.39% logical MBU** across all 20 benchmark points.

![Single-step decode MBU on RTX 4090D](paper/figures/rtx4090d_batch8_mbu.png)

<details>
<summary>Details · Baseline configurations and results</summary>

| Model | Batch | vLLM (backend / `torch.compile`) | SGLang (backend / `torch.compile`) | Results |
|---|---:|---|---|---|
| [Qwen3-0.6B](megakernel_models/qwen3_06b/hardware/rtx4090d/README.md#batch-8) | 8 | Triton / on | FlashInfer / on | [MAGOS](megakernel_models/qwen3_06b/hardware/rtx4090d/batch8/results.json) · [vLLM](megakernel_models/qwen3_06b/hardware/rtx4090d/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_06b/hardware/rtx4090d/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_06b/hardware/rtx4090d/batch8/baselines/mpk.json) |
| [Qwen3-1.7B](megakernel_models/qwen3_17b/hardware/rtx4090d/README.md#batch-8) | 8 | Triton / on | FlashInfer / on | [MAGOS](megakernel_models/qwen3_17b/hardware/rtx4090d/batch8/results.json) · [vLLM](megakernel_models/qwen3_17b/hardware/rtx4090d/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_17b/hardware/rtx4090d/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_17b/hardware/rtx4090d/batch8/baselines/mpk.json) |
| [Qwen3-4B](megakernel_models/qwen3_4b/hardware/rtx4090d/README.md#batch-8) | 8 | FlashInfer / on | FlashInfer / on | [MAGOS](megakernel_models/qwen3_4b/hardware/rtx4090d/batch8/results.json) · [vLLM](megakernel_models/qwen3_4b/hardware/rtx4090d/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_4b/hardware/rtx4090d/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_4b/hardware/rtx4090d/batch8/baselines/mpk.json) |
| [Llama 3.2 1B Instruct](megakernel_models/llama32_1b/hardware/rtx4090d/README.md#batch-8) | 8 | FlashInfer / on | Triton / on | [MAGOS](megakernel_models/llama32_1b/hardware/rtx4090d/batch8/results.json) · [vLLM](megakernel_models/llama32_1b/hardware/rtx4090d/batch8/baselines/vllm.json) · [SGLang](megakernel_models/llama32_1b/hardware/rtx4090d/batch8/baselines/sglang.json) · [MPK](megakernel_models/llama32_1b/hardware/rtx4090d/batch8/baselines/mpk.json) |
| [Llama 3.2 3B](megakernel_models/llama32_3b/hardware/rtx4090d/README.md#batch-8) | 8 | FlashInfer / on | FlashInfer / on | [MAGOS](megakernel_models/llama32_3b/hardware/rtx4090d/batch8/results.json) · [vLLM](megakernel_models/llama32_3b/hardware/rtx4090d/batch8/baselines/vllm.json) · [SGLang](megakernel_models/llama32_3b/hardware/rtx4090d/batch8/baselines/sglang.json) · [MPK](megakernel_models/llama32_3b/hardware/rtx4090d/batch8/baselines/mpk.json) |

[Baseline details](megakernel_models/baselines/README.md#rtx-4090d) · [MPK verification](megakernel_models/baselines/README.md#rtx-4090d-single-step-decode-mbu)

</details>

### RTX 5090

MAGOS achieves **74.71%–93.20% logical MBU** across all 20 benchmark points.

![Single-step decode MBU on RTX 5090](paper/figures/rtx5090_batch8_mbu.png)

<details>
<summary>Details · Baseline configurations and results</summary>

| Model | Batch | vLLM (backend / `torch.compile`) | SGLang (backend / `torch.compile`) | Results |
|---|---:|---|---|---|
| [Qwen3-0.6B](megakernel_models/qwen3_06b/hardware/rtx5090/README.md#batch-8) | 8 | Triton / on | FlashInfer / on | [MAGOS](megakernel_models/qwen3_06b/hardware/rtx5090/batch8/results.json) · [vLLM](megakernel_models/qwen3_06b/hardware/rtx5090/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_06b/hardware/rtx5090/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_06b/hardware/rtx5090/batch8/baselines/mpk.json) |
| [Qwen3-4B](megakernel_models/qwen3_4b/hardware/rtx5090/README.md#batch-8) | 8 | Triton / on | Triton / on | [MAGOS](megakernel_models/qwen3_4b/hardware/rtx5090/batch8/results.json) · [vLLM](megakernel_models/qwen3_4b/hardware/rtx5090/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_4b/hardware/rtx5090/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_4b/hardware/rtx5090/batch8/baselines/mpk.json) |
| [Qwen3-8B](megakernel_models/qwen3_8b/hardware/rtx5090/README.md#batch-8) | 8 | Triton / on | Triton / on | [MAGOS](megakernel_models/qwen3_8b/hardware/rtx5090/batch8/results.json) · [vLLM](megakernel_models/qwen3_8b/hardware/rtx5090/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8b/hardware/rtx5090/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8b/hardware/rtx5090/batch8/baselines/mpk.json) |
| [Llama 3.2 1B Instruct](megakernel_models/llama32_1b/hardware/rtx5090/README.md#batch-8) | 8 | Triton / on | Triton / on | [MAGOS](megakernel_models/llama32_1b/hardware/rtx5090/batch8/results.json) · [vLLM](megakernel_models/llama32_1b/hardware/rtx5090/batch8/baselines/vllm.json) · [SGLang](megakernel_models/llama32_1b/hardware/rtx5090/batch8/baselines/sglang.json) · [MPK](megakernel_models/llama32_1b/hardware/rtx5090/batch8/baselines/mpk.json) |
| [Llama 3.1 8B](megakernel_models/llama31_8b/hardware/rtx5090/README.md#batch-8) | 8 | Triton / on | Triton / on | [MAGOS](megakernel_models/llama31_8b/hardware/rtx5090/batch8/results.json) · [vLLM](megakernel_models/llama31_8b/hardware/rtx5090/batch8/baselines/vllm.json) · [SGLang](megakernel_models/llama31_8b/hardware/rtx5090/batch8/baselines/sglang.json) · [MPK](megakernel_models/llama31_8b/hardware/rtx5090/batch8/baselines/mpk.json) |

[Baseline details](megakernel_models/baselines/README.md#rtx-5090) · [MPK verification](megakernel_models/baselines/README.md#rtx-5090-single-step-decode-mbu)

</details>

### H100 SXM

MAGOS achieves **78.51%–88.68% logical MBU** across all 20 benchmark points.

![Single-step decode MBU on H100 SXM](paper/figures/qwen3_8_27b_h100_batch_mbu.png)

<details>
<summary>Details · Baseline configurations and results</summary>

| Model | Batch | vLLM (backend / `torch.compile`) | SGLang (backend / `torch.compile`) | Results |
|---|---:|---|---|---|
| [Qwen3.8-27B](megakernel_models/qwen3_8_27b/hardware/h100/README.md#batch-1) | 1 | FlashAttention 3 / on | FlashAttention 3 / on | [MAGOS](megakernel_models/qwen3_8_27b/hardware/h100/batch1/results.json) · [vLLM](megakernel_models/qwen3_8_27b/hardware/h100/batch1/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8_27b/hardware/h100/batch1/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8_27b/hardware/h100/batch1/baselines/mpk.json) |
| [Qwen3.8-27B](megakernel_models/qwen3_8_27b/hardware/h100/README.md#batch-2) | 2 | FlashAttention 3 / on | FlashAttention 3 / off | [MAGOS](megakernel_models/qwen3_8_27b/hardware/h100/batch2/results.json) · [vLLM](megakernel_models/qwen3_8_27b/hardware/h100/batch2/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8_27b/hardware/h100/batch2/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8_27b/hardware/h100/batch2/baselines/mpk.json) |
| [Qwen3.8-27B](megakernel_models/qwen3_8_27b/hardware/h100/README.md#batch-4) | 4 | FlashAttention 3 / on | FlashAttention 3 / off | [MAGOS](megakernel_models/qwen3_8_27b/hardware/h100/batch4/results.json) · [vLLM](megakernel_models/qwen3_8_27b/hardware/h100/batch4/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8_27b/hardware/h100/batch4/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8_27b/hardware/h100/batch4/baselines/mpk.json) |
| [Qwen3.8-27B](megakernel_models/qwen3_8_27b/hardware/h100/README.md#batch-8) | 8 | FlashAttention 3 / on | FlashAttention 3 / off | [MAGOS](megakernel_models/qwen3_8_27b/hardware/h100/batch8/results.json) · [vLLM](megakernel_models/qwen3_8_27b/hardware/h100/batch8/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8_27b/hardware/h100/batch8/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8_27b/hardware/h100/batch8/baselines/mpk.json) |
| [Qwen3.8-27B](megakernel_models/qwen3_8_27b/hardware/h100/README.md#batch-16) | 16 | FlashAttention 3 / on | FlashInfer / on | [MAGOS](megakernel_models/qwen3_8_27b/hardware/h100/batch16/results.json) · [vLLM](megakernel_models/qwen3_8_27b/hardware/h100/batch16/baselines/vllm.json) · [SGLang](megakernel_models/qwen3_8_27b/hardware/h100/batch16/baselines/sglang.json) · [MPK](megakernel_models/qwen3_8_27b/hardware/h100/batch16/baselines/mpk.json) |

[Baseline details](megakernel_models/baselines/README.md#h100-sxm) · [MPK verification](megakernel_models/qwen3_8_27b/hardware/h100/README.md#mirage-persistent-kernel-mpk)

</details>

### GOS ablation · Qwen3.5-4B · RTX 5090 · Batch 1

Joint optimization achieves the highest final MBU at every context length. At 8,192 tokens, MBU rises from **58.01%** with round-robin scheduling to **85.77%** with GOS. The solid line shows GOS and the dashed lines show the other six variants. [All seven variants and measurements](megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/report/README.md)

![Measured MBU over 30 rounds for all seven GOS variants at 8,192 tokens](megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/report/mbu_ctx8192.png)

### Hazy comparison · Llama 3.2 1B Instruct · H100 SXM · Batch 1

At 8,192 tokens, MAGOS takes **0.968 ms** per decode step (**84.45% logical MBU**), a **4.71×** speedup over Hazy (4.561 ms) on the same GPU. [Four-context results and KV checks](megakernel_models/llama32_1b/hardware/h100/batch1/report/megakernel.md) · [Reproduction](megakernel_models/llama32_1b/hardware/h100/README.md#reproduction)

## Quickstart

Run from the repository root with Python 3.10–3.12. This example uses [Qwen3-0.6B on an RTX 5090](megakernel_models/qwen3_06b/hardware/rtx5090/README.md#batch-8). For other GPUs, choose a matching [model and batch size](megakernel_models/README.md#target-matrix).

```bash
pip install -e ".[cuda,hf]"
magos download qwen3_06b

asset=megakernel_models/qwen3_06b/hardware/rtx5090/batch8
magos generate qwen3_06b --asset "$asset" --prompt "The capital of France is" --max-new-tokens 16
magos benchmark "$asset" megakernel
```

### Python API

Reuse the downloaded checkpoint to switch between Hugging Face and MAGOS decode without reloading the model.

```python
from megakernel_models import Engine

prompt = "The capital of France is"
with Engine.from_pretrained("qwen3_06b") as engine:
    print(engine.generate(prompt, max_new_tokens=16))
    engine.use_megakernel("megakernel_models/qwen3_06b/hardware/rtx5090/batch8")
    print(engine.generate(prompt, max_new_tokens=16))
    engine.use_hf()
```

The [model interface](megakernel_models/README.md) supports compatible Hugging Face causal LMs and the text components of supported multimodal models with `text_config`. You can use a model alias, a cached Hub ID, or a local checkpoint directory.

### CPU-only checks

Validate a published task graph and schedule without a GPU or model weights.

```bash
pip install -e ".[dev,plot]"
magos schedule --asset megakernel_models/qwen3_06b/hardware/rtx5090/batch8 --check-only
pytest -m "not gpu"
```

## Architecture

| Component | Role |
|---|---|
| [Megatemplate](Megatemplate/README.md) | Runs the persistent GPU kernel and manages instructions, shared memory, and synchronization. |
| [agent](agent/README.md) | Identifies stalls from GPU traces, schedules tasks, checks for cycles, and logs experiments. |
| [skills](skills/README.md) | Guides the agent through building, profiling, and optimizing megakernels. |
| [megakernel_models](megakernel_models/README.md) | Provides the inference API, model implementations, fixed inputs, schedules, and benchmark runners. |

[Environment manifests](envs/reproduction.toml) · [Plotting script](paper/plot_mbu.py) · [Tests](tests/)

## License

[Apache License 2.0](LICENSE) · [Third-party and model weight notices](THIRD_PARTY_NOTICES.md)
