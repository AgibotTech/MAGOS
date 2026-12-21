# GS · Task graph and schedule

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `heads-4-lag-2`

The graph divides each recurrent head into four bands. The schedule groups input projections, convolution, and state updates by key head across 170 workers.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 5.813 | 80.74% | +19.81% |
| 128 | 5.816 | 80.74% | +19.99% |
| 1,024 | 5.835 | 80.75% | +22.15% |
| 8,192 | 5.996 | 80.77% | +39.23% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/GS/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
