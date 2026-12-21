"""Shared Ada batch-eight measurement helpers; defers GPU imports until runtime."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import warnings

from agent.paths import BUILD, baseline_runtime
from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.baselines import repo_relative, rtx_results
from megakernel_models.config import resolve_checkpoint
from megakernel_models.spec import ModelSpec

CONTEXTS = (16, 128, 1024, 8192)
SCOPE = 'fixed_position_gpu_decode_to_full_logits'


def _find_cuda_home():
    if env_home := os.environ.get('CUDA_HOME'):
        candidate = Path(env_home)
        if (candidate / 'bin/nvcc').is_file():
            return candidate
    if nvcc := shutil.which('nvcc'):
        return Path(nvcc).resolve().parents[1]
    bundled = BUILD / 'toolchains/rtx4090d/cu130/nvidia/cu13'
    if (bundled / 'bin/nvcc').is_file():
        return bundled
    return None


def configure_cache(engine):
    """Keep build, download, and compiler scratch in the local build directory."""
    baseline_runtime()
    cuda = _find_cuda_home()
    if cuda is not None:
        os.environ['CUDA_HOME'] = str(cuda)
        for key, subdir in [('PATH', 'bin'), ('LIBRARY_PATH', 'lib'), ('LIBRARY_PATH', 'lib64'),
                            ('CPLUS_INCLUDE_PATH', 'include/cccl')]:
            path = cuda / subdir
            if path.is_dir():
                os.environ[key] = os.pathsep.join(filter(None, [str(path), os.environ.get(key)]))
    else:
        warnings.warn(
            f'CUDA nvcc not found via CUDA_HOME, PATH, or build/toolchains; proceeding without setting CUDA_HOME for {engine}',
            RuntimeWarning,
            stacklevel=2,
        )
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '8.9')
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('MAX_JOBS', '4')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '4')
    os.environ.update(
        VLLM_NO_USAGE_STATS='1',
        DO_NOT_TRACK='1',
        VLLM_ENABLE_V1_MULTIPROCESSING='0',
        VLLM_USE_V2_MODEL_RUNNER='1',
    )
    if engine == 'vllm':
        os.environ['TORCHINDUCTOR_MAX_AUTOTUNE_GEMM'] = '1'


def parse_args(engine):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--asset', required=True, type=Path)
    p.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    p.add_argument('--backend', required=True)
    p.add_argument('--contexts', nargs='+', type=int, choices=CONTEXTS, default=list(CONTEXTS))
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, required=True)
    p.add_argument('--graph', action=argparse.BooleanOptionalAction, required=True)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--reps', type=int, default=31)
    if engine == 'vllm':
        p.add_argument('--gpu-memory-utilization', type=float, default=0.92)
    else:
        p.add_argument('--mem-fraction-static', type=float, default=0.9)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.rounds < 1 or a.reps < 1:
        p.error('rounds and reps must be positive')
    a.asset = a.asset.resolve()
    if a.asset.parts[-3:] != ('hardware', 'rtx4090d', 'batch8'):
        p.error('expected an RTX 4090D batch8 asset')
    a.model = resolve_checkpoint(a.model) if a.model is not None else Asset(a.asset).checkpoint
    a.spec = ModelSpec.from_checkpoint(a.model)
    a.out = a.output
    configure_cache(engine)
    a.out.mkdir(parents=True, exist_ok=False)
    a.fixtures = load_inputs(a.asset)
    return a


def measure(step, expected, args, rows, context, rnd, order=None):
    import statistics
    import torch
    spec = getattr(args, 'spec', None) or ModelSpec.from_checkpoint(args.model)
    assert list(expected.shape) == [8, spec.vocab]
    assert torch.isfinite(expected).all()
    for _ in range(10):
        logits = step()
    assert torch.equal(expected, logits), 'warmup changed logits'
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for start, end in zip(starts, ends):
        start.record()
        logits = step()
        end.record()
    torch.cuda.synchronize()
    assert torch.equal(expected, logits), 'fixed-position replay changed logits'
    samples = [start.elapsed_time(end) * 1000 for start, end in zip(starts, ends)]
    rows.append(dict(context=context, round=rnd, median_us=statistics.median(samples),
                     samples_us=samples, replay_logits_exact=True))
    if rnd == 0:
        logits = logits.cpu()
        if order is not None:
            logits = logits[order]
        torch.save(logits, args.out / f'logits_context{context}.pt')
    print(f'round {rnd} ctx {context} {statistics.median(samples):.2f} us', flush=True)


def finish(engine, args, rows, resolved):
    from datetime import date
    import importlib.metadata
    import subprocess
    import torch
    gpu = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    assert cap == (8, 9), (gpu, cap)
    asset = Asset(args.asset)
    results = rtx_results(asset, args.out, rows, args.contexts, args.rounds)
    driver = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader', '-i', '0'],
        text=True).strip()
    version = importlib.metadata.version(engine)
    configuration = dict(engine=engine, version=version, torch=torch.__version__, cuda=torch.version.cuda,
                         gpu=gpu, model=repo_relative(args.model), dtype='bfloat16', batch_size=8,
                         contexts=list(args.contexts), full_cuda_graph=args.graph, max_model_len=8256, scope=SCOPE)
    qk_fusion = args.spec.qk_norm
    if engine == 'vllm':
        configuration.update(attention_backend=args.backend, resolved_attention_backends=resolved,
                             compile_mode=3 if args.compile else 0, compile_sizes=[8],
                             gpu_memory_utilization=args.gpu_memory_utilization, prefill_token_budget=2048,
                             qk_norm_rope_fusion=qk_fusion)
    else:
        configuration.update(attention_backend=resolved, compile=args.compile, serial_prefill=True,
                             fused_qk_norm_rope=qk_fusion, mem_fraction_static=args.mem_fraction_static)
    backend = {'triton': 'TRITON_ATTN', 'flashinfer': 'FLASHINFER'}.get(args.backend, args.backend)
    result = dict(model=asset.model, engine=engine, hardware='rtx4090d', driver=driver,
                  bandwidth_gbps=asset.config['accounting']['bandwidth_gbps'], weights_dtype='bfloat16', kv_dtype='bfloat16', tp=1, batch=8,
                  backend=f'{engine}_{backend}', version=version, torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=gpu, configuration=configuration,
                  measurement_date=date.today().isoformat(), inputs='inputs.json',
                  hf_reference='hf_reference.pt.gz', reproduce=f'{repo_relative(args.asset)}/run.sh {engine}',
                  scope=SCOPE, results=results, full_cuda_graph=args.graph,
                  exact_replay_all=all(r['replay_exact'] for r in results))
    if engine == 'vllm' and args.graph:
        result['native_vs_outer_exact_all'] = result['exact_replay_all']
    for name, data in [('samples', rows), ('results', result)]:
        (args.out / f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
