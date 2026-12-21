# Third-Party Notices and Attribution

MAGOS is released under the [Apache License 2.0](LICENSE). This repository references external submodules, baseline patches, and third-party model checkpoints governed by their own licenses.

## Git Submodules

Submodule contents are excluded from source archives. Clone each repository from [.gitmodules](.gitmodules) at the pinned revision below and initialize nested submodules where needed.

| Directory | Upstream Repository | Commit | License | Role |
|---|---|---|---|---|
| `third_party/hazy` | [HazyResearch/Megakernels](https://github.com/HazyResearch/Megakernels) | `7309cec801537b61fea3b50d7dfe454a6cde578e` | MIT | Persistent-CTA role/slot/page reference and H100 Llama 3.2 1B CUDA baseline |
| `third_party/kda` | [NVlabs/kda](https://github.com/NVlabs/kda) | `acdd79343c5e9d0c7cb96289f26fd3f1051ce785` | Apache-2.0 (code) / CC-BY-4.0 (docs, skills, assets) | Single-kernel tuning methodology, `ncu-report-skill`, and `KernelWiki` (nested submodules retain their own notices) |
| `third_party/mpk` | [mirage-project/mirage](https://github.com/mirage-project/mirage) | `63af900000d8928a885f7af7889a3448621e18a9` | Apache-2.0 | Mirage Persistent Kernel (MPK) baseline for RTX 4090D and RTX 5090 |

## External Serving Baselines

- **SGLang** ([sgl-project/sglang](https://github.com/sgl-project/sglang), Apache-2.0) and **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0) serving baselines are installed from pinned wheels declared in [envs/reproduction.toml](envs/reproduction.toml) rather than tracked as Git submodules.

## Baseline Patches and Upstream Forks

- **RTX MPK patches**: The RTX 5090 MPK build applies [envs/rtx5090/mpk/sm120.patch](envs/rtx5090/mpk/sm120.patch) (SM120 portability) and [envs/rtx5090/mpk/batch8.patch](envs/rtx5090/mpk/batch8.patch) (batch-8 compatibility) to `third_party/mpk`. The RTX 4090D build additionally applies [envs/rtx4090d/mpk/sm89.patch](envs/rtx4090d/mpk/sm89.patch) for model-specific RMSNorm epsilon on SM89.
- **H100 Qwen3.8-27B MPK baseline**: Built by [envs/h100/mpk/build.sh](envs/h100/mpk/build.sh) from the Apache-2.0 Qwen3.5 implementation in [Mirage PR #746](https://github.com/mirage-project/mirage/pull/746) (hosted in the PR author's fork `bill810975/mirage` prior to upstream merge), with local patches documented in [megakernel_models/qwen3_8_27b/hardware/h100/README.md](megakernel_models/qwen3_8_27b/hardware/h100/README.md).

## Model Weights, Reference Outputs, and Notices

This repository does not redistribute model weights; users download checkpoints directly from the original publishers subject to each publisher's license terms. Each published target includes compressed Hugging Face reference logit fixtures (`baselines/hf_reference.pt.gz`) solely for numerical verification against `baselines/inputs.json`, and they can also be regenerated locally via `magos reference`.

- **Meta Llama 3.1 and Llama 3.2 — Built with Llama**: `meta-llama/Llama-3.1-8B`, `meta-llama/Llama-3.2-1B-Instruct`, and `meta-llama/Llama-3.2-3B` are licensed under the Meta Llama 3.1 and Llama 3.2 Community Licenses (Copyright © Meta Platforms, Inc. All Rights Reserved). Access requires accepting Meta's license on Hugging Face before running `magos download` or `Engine.from_pretrained`.
- **Qwen3, Qwen3.5, and Qwen3.8**: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3.5-4B`, and `Qwen/Qwen3.8-27B` are released by the Qwen Team under the Apache License 2.0.
