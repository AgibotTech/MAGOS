# GOS ablation · Qwen3.5-4B · RTX 5090 · Batch 1

The seven variants explore every nonempty combination of task graph (G), operator (O), and schedule (S) edits. They share the same [round-robin (RR) baseline](../../README.md), inputs, and reference logits. The baseline assigns 84,456 tasks to 170 worker queues.

[Results across all four context lengths](report/README.md) · [Optimization procedure](../../../../../../skills/optimize-megakernel/SKILL.md)

| Variant | Tunable components | Kernel | Asset | Measurements | Decisions |
|---|---|---|---|---|---|
| [G](G/README.md) | Task graph | [Code](G/kernel/) | [Files](G/asset/) | [Analysis](G/analysis/README.md) | [Log](G/log.jsonl) |
| [O](O/README.md) | Operators | [Code](O/kernel/) | [Files](O/asset/) | [Analysis](O/analysis/README.md) | [Log](O/log.jsonl) |
| [S](S/README.md) | Schedule | [Code](S/kernel/) | [Files](S/asset/) | [Analysis](S/analysis/README.md) | [Log](S/log.jsonl) |
| [GO](GO/README.md) | Task graph and operators | [Code](GO/kernel/) | [Files](GO/asset/) | [Analysis](GO/analysis/README.md) | [Log](GO/log.jsonl) |
| [OS](OS/README.md) | Operators and schedule | [Code](OS/kernel/) | [Files](OS/asset/) | [Analysis](OS/analysis/README.md) | [Log](OS/log.jsonl) |
| [GS](GS/README.md) | Task graph and schedule | [Code](GS/kernel/) | [Files](GS/asset/) | [Analysis](GS/analysis/README.md) | [Log](GS/log.jsonl) |
| [GOS](GOS/README.md) | Task graph, operators, and schedule | [Code](GOS/kernel/) | [Files](GOS/asset/) | [Analysis](GOS/analysis/README.md) | [Log](GOS/log.jsonl) |

## Reproduction

Follow the [environment setup](../../README.md#reproduction), then run from the repository root. Set `arm` to any variant in the table.

```bash
arm=GOS
asset=megakernel_models/qwen3_5_4b/hardware/rtx5090/batch1/ablation/$arm/asset
magos schedule --asset "$asset" --check-only
magos benchmark "$asset" megakernel
```

Each variant uses one plan for all four context lengths. The benchmark measures single-step decode and checks eight consecutive steps from the 16- and 8,192-token prefixes. The logs retain the original experiment IDs. Intermediate search directories and profiler captures are omitted.
