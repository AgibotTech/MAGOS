# Qwen3.5-4B · RTX 5090

## Batch 1

All [seven GOS variants](batch1/ablation/README.md) start from the same round-robin (RR) plan. We time one GPU decode step from fixed inputs and cached state to full-vocabulary logits, excluding prefill, CPU scheduling, and sampling. Each cell reports **latency (ms) / logical MBU (%)**.

| Variant | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| [RR baseline](batch1/results.json) | 6.964 / 67.39% | 6.978 / 67.28% | 7.127 / 66.11% | 8.348 / 58.01% |

[Final results and search progress](batch1/ablation/report/README.md) · [Variant files and decision logs](batch1/ablation/README.md)

[Configuration](batch1/config.yaml) · [Task graph](batch1/dag.json.xz) · [Schedule](batch1/plan.json) · [Fixed inputs](batch1/baselines/inputs.json) · [Reference logits](batch1/baselines/hf_reference.pt.gz)

## Reproduction

Run from the repository root with Python 3.12, `uv`, and the [MAGOS CLI](../../../../README.md#quickstart). The MAGOS environment inherits PyTorch and CUDA from the host.

```bash
magos download qwen3_5_4b
envs/setup.sh rtx5090 megakernel_qwen35
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1
magos benchmark "$asset" megakernel
```

The benchmark measures all four context lengths and checks eight consecutive decode steps from the 16- and 8,192-token prefixes. To run an individual variant, use its [asset directory](batch1/ablation/README.md#reproduction).

## Implementation

The baseline uses BF16 operators, four attention history partitions, and one value head per recurrent-state task. The [schedule](batch1/plan.json) assigns 84,456 tasks to 170 worker queues in round-robin order.
