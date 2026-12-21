# GOS ablation results · Qwen3.5-4B · RTX 5090 · Batch 1

**GOS achieves the highest final logical MBU at all four context lengths.** At 8,192 tokens, it reaches **85.77%** versus **58.01%** for the shared round-robin (RR) baseline.

## Final results

Each cell shows logical MBU and the relative gain over RR in parentheses. Gains use unrounded measurements. Select a variant for latency, measurement sources, and reproduction commands. The validation files record separate runs where indicated.

| Variant | 16 tokens | 128 tokens | 1,024 tokens | 8,192 tokens |
|---|---:|---:|---:|---:|
| [RR](../../results.json) | 67.39% | 67.28% | 66.11% | 58.01% |
| [G](../G/README.md) | 81.12% (+20.38%) | 81.07% (+20.49%) | 81.06% (+22.62%) | 81.04% (+39.70%) |
| [O](../O/README.md) | 76.80% (+13.96%) | 76.68% (+13.96%) | 75.60% (+14.36%) | 68.05% (+17.30%) |
| [S](../S/README.md) | 71.27% (+5.75%) | 71.16% (+5.77%) | 69.83% (+5.63%) | 60.72% (+4.67%) |
| [GO](../GO/README.md) | 84.10% (+24.79%) | 84.06% (+24.94%) | 83.86% (+26.86%) | 82.97% (+43.03%) |
| [OS](../OS/README.md) | 82.84% (+22.92%) | 82.60% (+22.76%) | 80.43% (+21.67%) | 67.55% (+16.44%) |
| [GS](../GS/README.md) | 80.74% (+19.81%) | 80.74% (+19.99%) | 80.75% (+22.15%) | 80.77% (+39.23%) |
| [GOS](../GOS/README.md) | **86.83% (+28.85%)** | **86.78% (+28.98%)** | **86.56% (+30.94%)** | **85.77% (+47.84%)** |

## Search progress at 8,192 tokens

Round 1 shows the shared baseline. Rounds 2–30 show the measured candidate at each round, including regressions. The table above reports final verification, so its values can differ from the last point on a curve.

![Logical MBU over 30 rounds for all seven GOS variants](mbu_ctx8192.png)

Run `python -m paper.plot_mbu ablation` from the repository root to regenerate the figure from the [seven decision logs](../README.md).
