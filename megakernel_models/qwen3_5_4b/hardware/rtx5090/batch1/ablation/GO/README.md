# GO · Task graph and operators

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `p30`

The graph splits attention and recurrent work into smaller tasks. The projection operators process 32 rows per tile, and the schedule stays round-robin.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 5.581 | 84.10% | +24.79% |
| 128 | 5.585 | 84.06% | +24.94% |
| 1,024 | 5.618 | 83.86% | +26.86% |
| 8,192 | 5.836 | 82.97% | +43.03% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/GO/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
