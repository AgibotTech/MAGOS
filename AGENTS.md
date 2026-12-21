# Agent Development Guide

This repository develops and evaluates persistent decode megakernels through **GOS** (task **G**raph, **O**perator, **S**chedule) co-optimization. The architecture rests on three core pillars—`Megatemplate/`, `agent/`, and `skills/`—paired with generic Hugging Face inference and 17 published hardware targets in `megakernel_models/`.

## Repository Layout and Boundaries

- **`Megatemplate/`**: Persistent-CTA VM runtime, instruction encoding, barrier/synchronization primitives, shared-page handoff, and hardware descriptors (`Megatemplate/hardware.py`, `Megatemplate/arch/`).
- **`agent/`**: Measured trace wait-chain attribution (`agent/trace.py`), backward critical-path FIFO scheduling and cycle validation (`agent/dag.py`, `agent/schedule.py`), proposal logging (`agent/log.py`), and runtime paths (`agent/paths.py`).
- **`skills/`**: Structured runbooks for building backends (`skills/build-megakernel/`), diagnosing kernels (`skills/diagnose-megakernel/`), and running GOS optimization (`skills/optimize-megakernel/`). Load only the skill relevant to the current task.
- **`megakernel_models/`**: Generic HF `Engine` and weight-free `ModelSpec` (supporting arbitrary HF CausalLM and multimodal-with-`text_config` checkpoints), shared KV buffers, per-model configs (`megakernel_models/<model>/config.py`), hardware/batch assets (`megakernel_models/<model>/hardware/<hardware>/batch<N>/`), and baseline runners (`megakernel_models/baselines/`). See [target matrix](megakernel_models/README.md#target-matrix).
- **`envs/`**: Reference setup scripts and pinned dependency manifests (`envs/reproduction.toml`).
- **`tests/`**: CPU unit/plan suites (`pytest -m "not gpu"`) and GPU verification suites.

## Environment, Cache, and Checkpoint Conventions

- Call `agent.paths.local_runtime()` before importing GPU libraries in new scripts. It places compiler caches and run artifacts under `build/` (overridable via absolute or relative `MAGOS_BUILD_DIR`) without clobbering `$HF_HOME` or `~/.cache/huggingface/hub`.
- Checkpoints resolve generically for any HF Hub repo ID, local directory, `$HF_HOME` cache, `$MAGOS_MODEL_DIR`, or published alias (`magos download <repo-id-or-alias>`).
- Run CPU tests without a GPU via `pytest -m "not gpu"`.
- Unified CLI: `magos` (`python -m megakernel_models`), providing `download`, `generate`, `benchmark`, `trace`, `schedule`, `log`, and `hw`.

## Engineering Invariants

- **Single plan across contexts**: Every published asset uses one implementation, DAG, and FIFO schedule across 16, 128, 1,024, and 8,192 tokens. Runtime sequence length changes attention work, not the plan.
- **Dense BF16 row order on RTX 5090**: Read projection matrices in native dense BF16 row order and preserve checkpoint element ordering when stacking weights.
- **Explicit role separation**: Keep `controller`, `dependent_loader`, `nondependent_loader`, `consumer`, and `storer` roles explicit. Current RTX 5090 backends use 16 consumer warps, 4 management warps, double instruction slots, and phased shared pages.
- **Plain numerical validation**: Check finite logits, cosine similarity, max absolute error, RMSE, and top-1 agreement against `baselines/hf_reference.pt.gz`. Record failures plainly without adding extra approval gates or hash registries.
- **Clean asset boundaries**: Keep live experiments, profiles, and candidate code inside gitignored `searchwork/` (logged to `searchwork/log.jsonl`, with `searchwork/code/` snapshotted every 5 new proposals). Keep summaries in sibling `analysis/`. Update a published asset's DAG, plan, and `results.json` together only after an independently repeated improvement.

## GOS Workflow Rules

- **GOS definitions**:
  - **Task graph (`G`)**: Task decomposition and dependency edges (`dag.json.xz`). Changing the DAG invalidates previous plan task IDs.
  - **Operator (`O`)**: Numerical kernels, tiling, prefetching, and shared-page protocol (`engine.py`, `ops/`).
  - **Schedule (`S`)**: Worker assignment, FIFO order, and discrete cost weights (`plan.json`).
- **Trace before optimizing**: Inspect measured role intervals and dependency waits with `magos trace` (`python -m agent trace`), tracing waits back to observed releases and leaving missing or ambiguous publishers unresolved. Use `trace --pm` only with samples captured from the exact same instrumented launch. Measure final timings with tracing off, reporting single-step GPU decode latency separately from end-to-end TTFT/TPOT.
- **Scheduling discipline**:
  - Validate manual or generated FIFOs on CPU via `magos schedule --asset "$asset" --plan FILE --check-only`.
  - Count the initial switch from round-robin (RR) to two-heap backward critical-path scheduling as one `schedule` proposal (typically starting from unit costs).
  - When tiling, fusion, or splitting changes, regenerate the DAG and nominal GMEM bytes, measure under RR first, and log the DAG, RR plan, and operator changes together as one `graph` (`G`) proposal.
  - Follow-up `schedule` (`S`) proposals start from the new DAG's RR baseline, scaling prior costs by nominal GMEM bytes at fixed opcode/layer coefficients.
  - Record each proposal once via `magos log` (`python -m agent log`); attach discrete cost trials and direct FIFO edits to the same proposal ID.

For single-kernel CUDA tuning, Nsight Compute (NCU) methodology, and GPU architecture references, initialize `third_party/kda` (`git submodule update --init --recursive -- third_party/kda`).
