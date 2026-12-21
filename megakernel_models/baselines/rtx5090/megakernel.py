"""Replay a published batch-eight plan on the shared engine comparison fixtures."""
import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
from statistics import geometric_mean, median

import yaml

from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.config import resolve_checkpoint
from agent.paths import local_runtime
from megakernel_models.metrics import reference_logits, batch_stats, mbu, useful_bytes


def load_engine(asset, cfg, model_path=None):
    local_runtime()
    import torch

    torch.set_num_threads(8)
    torch.backends.cuda.enable_cudnn_sdp(False)
    return Asset(asset).load(model_path, timing="off")


def measure(asset, cfg, engine, output=None):
    import torch

    model = cfg['model']
    batch = cfg['batch']
    fixtures = load_inputs(asset)
    references = reference_logits(asset / "baselines")
    results = []
    with torch.inference_mode():
        for context in cfg['contexts']:
            fixture = fixtures[str(context)]
            tokens = torch.tensor(fixture['tokens'], dtype=torch.long, device='cuda')
            engine.prefill(fixture['prompts'])
            # At fixed position only the new KV row is overwritten on replay.
            def forward():
                engine.bufs.hidden.copy_(engine.embed[tokens])
                engine.run()

            forward()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                forward()
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            samples = []
            for _ in range(3):
                events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                          for _ in range(31)]
                for start, end in events:
                    start.record()
                    graph.replay()
                    end.record()
                torch.cuda.synchronize()
                samples.append([start.elapsed_time(end) * 1000 for start, end in events])
            actual = engine.bufs.logits.cpu()
            if output is not None:
                torch.save(actual, output / f'logits_context{context}.pt')
            expected = references[int(context)]
            if actual.shape != expected.shape:
                raise ValueError(f'Logit shapes differ at context {context}')
            stats = batch_stats(actual, expected)
            elapsed = median(map(median, samples))
            accounting = cfg['accounting']
            numerical = cfg['numerical']
            require_finite = bool(numerical.get('require_finite', True))
            require_top1 = bool(numerical.get('require_top1', numerical.get('top1_required', False)))
            results.append(dict(context=context, gpu_decode_us=elapsed, samples_us=samples,
                                logical_bytes=useful_bytes(accounting, context, batch),
                                mbu=mbu(accounting, context, elapsed,
                                        accounting['bandwidth_gbps'], batch),
                                numerics=stats,
                                numerical_pass=((not require_finite or stats['finite'])
                                                and stats['cosine'] >= numerical['cosine_min']
                                                and (not require_top1 or stats['top1_match']))))
            print(model, context, elapsed, stats['cosine'], flush=True)
            del graph
    return dict(model=model, hardware=cfg['hardware'], batch=batch, engine='megakernel', plan='plan.json',
                  measurement_date=datetime.now().astimezone().isoformat(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  cutlass_dsl=version('nvidia-cutlass-dsl'), transformers=version('transformers'),
                  inputs='baselines/inputs.json', hf_reference='baselines/hf_reference.pt.gz',
                  scope='fixed-position CUDA graph from embedding gather through full logits, tracing off',
                  statistic='median of three round medians, 31 CUDA event samples per round, 5 warmups',
                  generation_ttft_us=None, generation_tpot_us=None, results=results)


def benchmark(asset, output, model_path=None):
    cfg = yaml.safe_load((asset / 'config.yaml').read_text())
    output.mkdir(parents=True, exist_ok=False)
    local_runtime()
    import torch

    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    checkpoint = resolve_checkpoint(model_path) if model_path is not None else None
    engine = load_engine(asset, cfg, checkpoint)
    report = measure(asset, cfg, engine, output)
    report['memory_bytes'] = dict(device_total=total, device_free_before_load=free,
                                  pytorch_peak_allocated=torch.cuda.max_memory_allocated(),
                                  pytorch_peak_reserved=torch.cuda.max_memory_reserved())
    (output / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if not all(row['numerical_pass'] for row in report['results']):
        raise ValueError(f'Logits failed comparison with the shared HF reference. See {output / "results.json"}')


def plan_evaluator(asset, model_path, cfg):
    """Compare alternative queues against this process's published-plan replay."""
    engine = load_engine(asset, cfg, model_path)
    baseline = measure(asset, cfg, engine)['results']

    def evaluate(queues):
        engine.use_plan(queues=queues)
        cases = measure(asset, cfg, engine)['results']
        if not all(row['numerical_pass'] for row in cases):
            raise ValueError('Candidate failed the published per-request cosine threshold')
        ratios = [row['gpu_decode_us'] / ref['gpu_decode_us']
                  for row, ref in zip(cases, baseline, strict=True)]
        return dict(score=geometric_mean(ratios), cases=cases)

    return evaluate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, required=True)
    parser.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.asset, args.output, model_path=args.model)
