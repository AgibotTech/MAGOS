# GOS · Task graph, operators, and schedule

Qwen3.5-4B · RTX 5090 · Batch 1 · Selected configuration `l28`

The selected kernel combines four column ranges per recurrent head, 32 history stripes, and three projection buffers. The search also tested alternative schedules and selected round-robin placement for the final graph.

## Results

| Context (tokens) | Decode (ms) | Logical MBU | MBU gain vs. RR |
|---:|---:|---:|---:|
| 16 | 5.405 | 86.83% | +28.85% |
| 128 | 5.410 | 86.78% | +28.98% |
| 1,024 | 5.443 | 86.56% | +30.94% |
| 8,192 | 5.646 | 85.77% | +47.84% |

[Shared baseline](../../results.json) · [All seven variants](../report/README.md) · [Measurement details](analysis/README.md)

## Reproduction

After [environment setup](../../../README.md#reproduction), run from the repository root.

```bash
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/GOS/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

[Kernel](kernel/) · [Configuration](asset/config.yaml) · [Task graph](asset/dag.json.xz) · [Schedule](asset/plan.json) · [Validation](asset/results.json) · [Decision log](log.jsonl)
