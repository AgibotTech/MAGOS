# O · Operators

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `op29`

The operators overlap BF16 projection loads with computation and map adjacent lanes to adjacent recurrent-state columns. The baseline graph and round-robin queues stay fixed.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 6.111 | 76.80% | +13.96% |
| 128 | 6.123 | 76.68% | +13.96% |
| 1,024 | 6.232 | 75.60% | +14.36% |
| 8,192 | 7.116 | 68.05% | +17.30% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/O/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
