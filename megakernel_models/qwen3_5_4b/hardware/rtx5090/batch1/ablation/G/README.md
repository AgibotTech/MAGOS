# G · Task graph

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `d29`

The graph splits each recurrent head into four column ranges and each KV history into 32 stripes. It assigns 48,432 tasks to workers in round-robin order.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 5.785 | 81.12% | +20.38% |
| 128 | 5.791 | 81.07% | +20.49% |
| 1,024 | 5.812 | 81.06% | +22.62% |
| 8,192 | 5.975 | 81.04% | +39.70% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/G/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
