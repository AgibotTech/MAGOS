# S · Schedule

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `024-dense-address-wave / stride5`

The schedule changes task placement and order across 170 worker queues. The 84,456 tasks, dependencies, and operators stay fixed.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 6.585 | 71.27% | +5.75% |
| 128 | 6.598 | 71.16% | +5.77% |
| 1,024 | 6.747 | 69.83% | +5.63% |
| 8,192 | 7.975 | 60.72% | +4.67% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/S/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
