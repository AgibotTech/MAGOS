"""Shared H100 hybrid fixed-state protocol; import before GPU libraries."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import time

from agent.paths import local_runtime
from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.baselines import repo_relative
from megakernel_models.config import resolve_checkpoint
from megakernel_models.metrics import reference_logits, numerical_stats, useful_bytes, mbu
from megakernel_models.spec import ModelSpec
from Megatemplate.hardware import load_hardware

ROOT = local_runtime()

BATCHES = (1, 2, 4, 8, 16)
CONTEXTS = (16, 128, 1024, 8192)
HARDWARE = 'h100'
PROFILE = load_hardware(HARDWARE)
ASSETS = ROOT / 'megakernel_models/qwen3_8_27b/hardware' / HARDWARE


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(portable(value), indent=2, default=str, allow_nan=False) + '\n')
    temp.replace(path)


def portable(value):
    """Strip the checkout's machine-specific prefix from exported evidence."""
    if isinstance(value, (str, Path)) and Path(value).is_absolute():
        return repo_relative(value)
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable(v) for v in value]
    return value


def parser(engine):
    p = argparse.ArgumentParser(description=f'{engine} H100 hybrid fixed-state benchmark')
    p.add_argument('--model', type=str, default='qwen3_8_27b')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batches', nargs='+', type=int, default=list(BATCHES))
    p.add_argument('--capture-batches', nargs='+', type=int, help='Engine graph sizes, including all measured batches')
    p.add_argument('--contexts', nargs='+', type=int, default=list(CONTEXTS))
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--reps', type=int, default=11)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--graph', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--memory-fraction', type=float, default=.90)
    return p


def fixture(batch, context):
    public = ASSETS / f'batch{batch}/baselines'
    data = load_inputs(public.parent, [context])[str(context)]
    path = public / 'hf_reference.pt.gz'
    refs = reference_logits(public)
    return dict(prompts=data['prompts'], tokens=data['tokens'],
                reference=refs[context].float(), source=portable(path))


def telemetry():
    fields = 'driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used'
    p = subprocess.run(['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    return dict(fields=fields.split(','), rows=p.stdout.strip().splitlines(), unix_ns=time.time_ns())


class Snapshot:
    """Copies restore recurrent/conv state OUTSIDE the CUDA event interval.

    Targets must be the same persistent storage used by the production graph.
    Full-attention writes only replace the fixed position; earlier KV is unchanged.
    """
    def __init__(self, tensors):
        self.targets = list(tensors)
        self.saved = [t.clone() for t in self.targets]

    def restore(self):
        for t, s in zip(self.targets, self.saved):
            t.copy_(s)

    def equals(self):
        import torch
        return all(torch.equal(t, s) for t, s in zip(self.targets, self.saved))

    @property
    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.targets)


def measure(fn, restore, *, warmup, reps):
    import torch
    for _ in range(warmup):
        restore()
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for begin, end in zip(starts, ends):
        restore()
        begin.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1000 for s, e in zip(starts, ends)]


def record(args, engine, batch, context, rnd, samples, logits, fx, **extra):
    import torch
    actual = logits.detach().cpu().clone()
    assert actual.shape == fx['reference'].shape
    numeric = numerical_stats(actual, fx['reference'])
    row = dict(engine=engine, batch=batch, context=context, round=rnd,
               gpu_decode_us=statistics.median(samples), samples_us=samples,
               ttft_us=None, tpot_us=None, numerics=numeric,
               numerical_pass=numeric['finite'] and numeric['cosine'] >= .999 and numeric['top1_match'],
               reference=fx['source'], decode_input_tokens=fx['tokens'],
               scope='fixed_position_gpu_decode_to_full_logits',
               recurrent_state_restore='outside timing; warms caches', **extra)
    if rnd == 0:
        torch.save(actual, args.output / f'logits_b{batch}_context{context}.pt')
    with (args.output / 'raw_samples.jsonl').open('a') as f:
        f.write(json.dumps(row, default=str, allow_nan=False) + '\n')
    print('FIXED_DECODE', engine, batch, context, rnd, round(row['gpu_decode_us'], 2),
          'us', 'cosine', round(numeric['cosine'] or 0, 8), 'top1', numeric['top1_match'], flush=True)
    return row


def summarize(args, config, rows, batch):
    import torch
    config['actual_precision_flags'] = dict(
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    asset = Asset(ASSETS / f'batch{batch}')
    ac = asset.config['accounting']
    results = []
    for context in args.contexts:
        rr = [r for r in rows if r['batch'] == batch and r['context'] == context]
        assert len(rr) == args.rounds, (batch, context, len(rr))
        us = statistics.median(r['gpu_decode_us'] for r in rr)
        results.append(dict(context=context, gpu_decode_us=us,
            round_medians_us=[r['gpu_decode_us'] for r in rr], samples_us=[r['samples_us'] for r in rr],
            logical_bytes=useful_bytes(ac, context, batch),
            mbu=mbu(ac, context, us, ac['bandwidth_gbps'], batch),
            numerical_pass=all(r['numerical_pass'] for r in rr), numerics=rr[0]['numerics'],
            replay_exact=all(r['replay_exact'] for r in rr), ttft_us=None, tpot_us=None))
    return dict(model=asset.model, hardware=asset.hardware, batch=batch, engine=config['engine'],
                configuration=config, results=results)


def finish(args, config, rows):
    for batch in args.batches:
        directory = args.output if len(args.batches) == 1 else args.output / f'batch{batch}'
        write(directory / 'results.json', summarize(args, config, rows, batch))


def metadata(args, engine, **extra):
    from dataclasses import asdict
    import torch
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.manual_seed(20261118)
    gpu = torch.cuda.get_device_name()
    cap = tuple(torch.cuda.get_device_capability())
    if cap != PROFILE.device.compute_capability:
        raise ValueError(f'{HARDWARE} expects SM {PROFILE.device.compute_capability}, found {gpu} (SM {cap})')
    args.model = resolve_checkpoint(args.model)
    spec = ModelSpec.from_checkpoint(args.model)
    raw_args = {k: v for k, v in vars(args).items() if k != 'spec'}
    args.spec = spec
    result = dict(engine=engine, version=importlib.metadata.version(engine), torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=gpu, hardware=HARDWARE,
                  bandwidth_gbps=PROFILE.device.gmem_bandwidth_gbps,
                  arguments=raw_args, text_dimensions=asdict(spec),
                  checkpoint=portable(args.model), model_type=spec.model_type,
                  weights_dtype='bfloat16', kv_dtype='bfloat16', recurrent_dtype='float32',
                  tp=1, quantization=None, tracing=False, **extra)
    write(args.output / 'run.json', result)
    return result
