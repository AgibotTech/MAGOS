# OS · Operators and schedule

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `OS-29 / cost0`

The operators alternate between two projection buffers. The scheduler prioritizes tasks on the critical path while preserving the original 84,456 tasks and dependencies.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 5.666 | 82.84% | +22.92% |
| 128 | 5.685 | 82.60% | +22.76% |
| 1,024 | 5.858 | 80.43% | +21.67% |
| 8,192 | 7.169 | 67.55% | +16.44% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/OS/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
