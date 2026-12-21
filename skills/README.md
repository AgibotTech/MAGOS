# Agent Skills

The skills guide MAGOS through building, diagnosing, and tuning megakernels. Each of the [17 published targets](../megakernel_models/README.md#target-matrix) uses one task graph and schedule across four context lengths.

| Task | Entry Point |
|---|---|
| Implement model operators, task dependencies, and shared-page protocols on `Megatemplate` | [build-megakernel](build-megakernel/SKILL.md) |
| Localize stalls with role traces, DAG chains, and NSYS/NCU; propose GOS experiments | [diagnose-megakernel](diagnose-megakernel/SKILL.md) |
| Apply GOS (Task Graph, Operator, Schedule) changes and re-benchmark | [optimize-megakernel](optimize-megakernel/SKILL.md) |
