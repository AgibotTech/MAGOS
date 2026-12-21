"""Time the published decoder with HF prefill or run the two upstream comparisons."""
import argparse
import json
import multiprocessing
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from agent.dag import save_plan

from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.config import resolve_checkpoint
from Megatemplate.hardware import check_current_device, load_hardware
from agent.paths import BUILD, local_runtime

ROOT = local_runtime()

import torch
import transformers
import yaml

from megakernel_models.baselines import repo_relative
from megakernel_models.metrics import aggregate_stats, reference_logits, mbu, relative_score, useful_bytes

SOURCE = ROOT / "third_party/hazy"


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def time_replays(graph, before=None):
    for _ in range(25):
        if before is not None:
            before.replay()
        graph.replay()
    rounds = []
    for _ in range(3):
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(31)]
        for start, end in pairs:
            if before is not None:
                before.replay()
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        rounds.append([1000 * start.elapsed_time(end) for start, end in pairs])
    return dict(median_us=statistics.median(statistics.median(row) for row in rounds),
                samples_us=rounds)


def compare(actual, reference):
    x, y = actual.float().flatten(), reference.float().flatten()
    assert x.shape == y.shape, (x.shape, y.shape)
    error = x - y
    return dict(finite=bool(x.isfinite().all() and y.isfinite().all()),
                cosine=torch.nn.functional.cosine_similarity(x, y, dim=0).item(),
                max_abs=error.abs().max().item(), rmse=error.square().mean().sqrt().item(),
                actual_top1=x.argmax().item(), reference_top1=y.argmax().item())


def gpu_snapshot(uuid):
    fields = "driver_version,clocks.sm,clocks.mem,pstate,power.draw"
    state = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=" + fields,
                                     "--format=csv,noheader,nounits"], text=True).strip()
    apps = [line.strip() for line in subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True).splitlines() if line.strip()]
    return dict(zip(fields.split(","), state.split(", "))) | {
        "compute_pids": apps, "unix_time": time.time()}


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def measure_scopes(decode_graph, kernel_graph, prep_graph, uuid, *, exclusive_gpu=False):
    if not exclusive_gpu:
        before = gpu_snapshot(uuid)
        full = time_replays(decode_graph)
        core = time_replays(kernel_graph, before=prep_graph)
        after = gpu_snapshot(uuid)
        for snapshot in (before, after):
            snapshot["compute_process_count"] = len(snapshot.pop("compute_pids"))
        return full, core, before, after, 1

    own_pid = str(os.getpid())
    while True:
        before = gpu_snapshot(uuid)
        if before["compute_pids"] != [own_pid]:
            time.sleep(1)
            continue
        command = ["stdbuf", "-oL", "nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                   "--format=csv,noheader,nounits", "-lms", "250"]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as monitor:
            try:
                first_pid = monitor.stdout.readline().strip()
                if not first_pid:
                    raise RuntimeError("GPU compute-process sampler did not start")
                full = time_replays(decode_graph)
                core = time_replays(kernel_graph, before=prep_graph)
                if monitor.poll() is not None:
                    raise RuntimeError("GPU compute-process sampler exited during timing")
            finally:
                monitor.terminate()
                remaining = monitor.communicate()[0].splitlines()
        observations = [first_pid, *remaining]
        after = gpu_snapshot(uuid)
        if set(observations) == {own_pid} and after["compute_pids"] == [own_pid]:
            for snapshot in (before, after):
                snapshot["compute_process_count"] = len(snapshot.pop("compute_pids"))
            return full, core, before, after, len(observations)


@torch.inference_mode()
def measure(args, output=None, *, plan=None):
    device = "cuda:0"
    check_current_device(load_hardware("h100"), exact_sm_count=False)
    props = torch.cuda.get_device_properties(device)
    model_path = resolve_checkpoint(args.model)
    if args.backend == "megakernel":
        engine = Asset(args.asset).load(model_path, plan=plan)
        globs, words, kernel = engine.globs, engine.instructions, engine.run

        def prepare_case(case, token):
            engine.prefill(case["prompts"])
            engine.token.copy_(token)
            return engine.prepare
    else:
        sys.path.insert(0, str(SOURCE))
        from megakernels.dispatch import make_mk_interpreter, make_schedule_builder
        from megakernels.llama import LlamaForCausalLM
        from megakernels.model_types import BatchState, ExtraModelConfig
        from megakernels.scheduler import assign_to_sms, tensorize_instructions

        extra = ExtraModelConfig(interleave_rope=True, max_batch_size=1, max_len_override=16384)
        model = LlamaForCausalLM.from_pretrained(str(model_path), extra_config=extra, device=device)
        engine = None
        if args.backend == "hazy-port":
            from megakernels.demos.latency.scheduler import make_globals
            from .batch1.hazy.engine import Engine
            globs = make_globals(model)
            engine = Engine(globs, Path(__file__).parent / "batch1/hazy", plan=plan)
            words, kernel = engine.instructions, engine.run
        else:
            schedule = make_schedule_builder("latency").build(model)
            globs = schedule.globs
            tensorize_instructions(globs, assign_to_sms("rr", schedule=schedule))
            interpreter = make_mk_interpreter("latency", args.binary_dir)
            words = globs.instructions

            def kernel():
                interpreter.interpret(globs)

        def prepare_case(case, token):
            prefix = torch.tensor(case["prompts"], device=device)
            positions = torch.arange(prefix.size(1), device=device).unsqueeze(0)
            model.model(BatchState(input_ids=prefix, position_ids=positions))
            if engine is not None and hasattr(engine, "bind_prepare"):
                return engine.bind_prepare(model.model.embed_tokens.embed_tokens.weight, token)

            def prepare():
                hidden = model.model.embed_tokens(BatchState(input_ids=token)).hidden_states
                globs.hidden_states.copy_(hidden.reshape_as(globs.hidden_states))
                globs.barriers.zero_()
            return prepare

    config = yaml.safe_load((args.asset / "config.yaml").read_text())
    accounting = dict(config["accounting"])
    hardware = yaml.safe_load((ROOT / "Megatemplate/arch/h100.yaml").read_text())
    peak = accounting["bandwidth_gbps"] = hardware["device"]["gmem_bandwidth_gbps"]
    inputs = load_inputs(args.asset)
    reference = reference_logits(args.asset / "baselines")
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    report = dict(model=config["model"], batch=1, dtype="bfloat16",
                  prefill="transformers" if args.backend == "megakernel" else "hazy",
                  gpu=props.name, sm_count=props.multi_processor_count,
                  torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                  accounting=accounting, schedule="upstream latency/rr, one attention partition",
                  instruction_tensor_shape=list(words.shape),
                  timing="CUDA events, graph replay, 25 warmups per scope, median of 3 round medians",
                  contexts=[])
    if args.backend != "megakernel":
        report.update(upstream_commit=revision(SOURCE), thunderkittens_commit=revision(SOURCE / "ThunderKittens"))
    report["backend"] = args.backend
    if engine is not None:
        report["schedule"] = repo_relative(plan) if plan else "asset plan.json"
    requested = getattr(args, "context", None)
    if requested is not None and requested not in config["contexts"]:
        raise ValueError(f"Unsupported context {requested}")
    for ctx in config["contexts"] if requested is None else [requested]:
        case = inputs[str(ctx)]
        token = torch.tensor(case["tokens"], device=device).reshape(1, 1)
        prepare = prepare_case(case, token)
        golden = reference[ctx].to(device)
        globs.pos_id = ctx

        def decode():
            prepare()
            kernel()

        decode()
        torch.cuda.synchronize()
        prep_graph = capture(prepare)
        kernel_graph = capture(kernel)
        decode_graph = capture(decode)
        # Require the measured graph to produce all logits from the prefilled state.
        globs.logits.fill_(float("nan"))
        decode_graph.replay()
        quality = compare(globs.logits, golden)
        first = globs.logits.clone()
        decode_graph.replay()
        quality["replay_equal"] = torch.equal(first, globs.logits)
        full, core, before, after, count = measure_scopes(
            decode_graph, kernel_graph, prep_graph, uuid,
            exclusive_gpu=getattr(args, "exclusive_gpu", False),
        )
        full["mbu"] = mbu(accounting, ctx, full["median_us"], peak)
        core_accounting = dict(accounting, embedding_bytes_per_request=0)
        core["mbu"] = mbu(core_accounting, ctx, core["median_us"], peak)
        row = dict(context=ctx, attended_tokens=ctx + 1, input_token=int(token.item()),
                   useful_bytes=useful_bytes(accounting, ctx), numerical=quality,
                   gpu_before=before, gpu_after=after, occupancy_samples_in_window=count,
                   gpu_decode=full, megakernel_only=core)
        report["contexts"].append(row)
        print(ctx, full["median_us"], full["mbu"], quality, flush=True)
        if output is not None:
            output.write_text(json.dumps(report, indent=2) + "\n")
    checks = [case["numerical"] for case in report["contexts"]]
    numerical = config["numerical"]
    require_finite = bool(numerical.get("require_finite", True))
    require_top1 = bool(numerical.get("require_top1", numerical.get("top1_required", True)))
    if not all((not require_finite or q["finite"])
               and q["cosine"] >= numerical["cosine_min"]
               and (not require_top1 or q["actual_top1"] == q["reference_top1"]) for q in checks):
        raise ValueError("At least one context failed the H100 asset numerical criteria")
    return report


def plan_evaluator(asset, model, cfg):
    if cfg["batch"] != 1:
        raise ValueError("The H100 Llama hand port supports batch 1")
    args = SimpleNamespace(backend="megakernel", asset=asset,
                           model=model or Asset(asset).checkpoint)
    baseline = {}

    def evaluate(queues):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            save_plan(path, queues)
            report = measure(args, plan=path)
        cases = []
        for row in report["contexts"]:
            ctx = row["context"]
            latency = row["gpu_decode"]["median_us"]
            cases.append(dict(context=ctx, baseline_gpu_decode_us=baseline.setdefault(ctx, latency),
                              candidate_gpu_decode_us=latency, mbu=row["gpu_decode"]["mbu"],
                              vs_hf=row["numerical"]))
        return dict(score=relative_score(cases), cases=cases)

    return evaluate


def summarize(runs, cosine_min):
    accounting = runs[0]["accounting"]
    peak = accounting["bandwidth_gbps"]
    rows = []
    for pair in zip(*(run["contexts"] for run in runs), strict=True):
        ctx = pair[0]["context"]
        if any(case["context"] != ctx for case in pair):
            raise ValueError("Context order differs between runs")
        checks = [case["numerical"] for case in pair]
        stats = aggregate_stats([dict(q, top1_match=q["actual_top1"] == q["reference_top1"]) for q in checks])
        us = statistics.median(case["gpu_decode"]["median_us"] for case in pair)
        core = statistics.median(case["megakernel_only"]["median_us"] for case in pair)
        rows.append(dict(context=ctx, gpu_decode_us=us, logical_bytes=useful_bytes(accounting, ctx),
                         mbu=mbu(accounting, ctx, us, peak), megakernel_only_us=core,
                         megakernel_only_mbu=mbu(dict(accounting, embedding_bytes_per_request=0), ctx, core, peak),
                         numerics=stats, numerical_pass=stats["finite"] and stats["top1_match"]
                         and stats["cosine"] >= cosine_min))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hazy", "hazy-port", "megakernel"), default="hazy")
    parser.add_argument("--asset", required=True, type=Path)
    parser.add_argument("--model", default="llama32_1b", help="Checkpoint path, alias, or HF repo ID")
    parser.add_argument("--binary-dir", type=Path, default=BUILD / "h100/hazy")
    parser.add_argument("--context", type=int, help="Measure only this history length with the same plan")
    parser.add_argument("--exclusive-gpu", action="store_true",
                        help="Wait until only this process uses the GPU during timing")
    parser.add_argument("--output", type=Path, help="New run directory (defaults to build/runs/h100/)")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    else:
        parent = BUILD / "runs/h100"
        parent.mkdir(parents=True, exist_ok=True)
        args.output = Path(tempfile.mkdtemp(prefix=f"llama32-1b-{args.backend}-", dir=parent))
    print(f"Writing measurements to {args.output.resolve()}", flush=True)
    runs = []
    for number in (1, 2):
        output = args.output / f"run-{number}.json"
        worker = multiprocessing.get_context("spawn").Process(target=measure, args=(args, output))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f"Measurement {number} failed (exit {worker.exitcode}); see {args.output}")
        runs.append(json.loads(output.read_text()))

    asset = Asset(args.asset)
    rows = summarize(runs, asset.config["numerical"]["cosine_min"])
    report = dict(model=asset.model, hardware=asset.hardware, batch=asset.batch,
                  engine=args.backend, results=rows, runs=runs)
    for row in rows:
        print(f"{row['context']:5d}  kernel {row['megakernel_only_us']:.1f} µs ({row['megakernel_only_mbu']:.2%})"
              f"  decode {row['gpu_decode_us']:.1f} µs ({row['mbu']:.2%})")
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
