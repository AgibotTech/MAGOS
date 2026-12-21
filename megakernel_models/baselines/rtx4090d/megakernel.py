"""Replay a released Ada batch-eight plan against the shared engine fixtures."""
import argparse
from datetime import date
from importlib import metadata
import json
from pathlib import Path
import statistics
import subprocess

from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.config import resolve_checkpoint
from megakernel_models.spec import ModelSpec
from agent.paths import local_runtime

ROOT = local_runtime()

import torch

from agent.dag import load
from megakernel_models.metrics import reference_logits, useful_bytes, mbu, numerical_stats
from .common import SCOPE, measure


def load_engine(target, model_path=None):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    torch.backends.cuda.enable_cudnn_sdp(False)
    engine = target.load(model_path, timing="off")
    published = load(target.path / "dag.json.xz")
    graph = engine.graph()
    if published.tasks != graph.tasks or published.parents != graph.parents:
        raise ValueError("Executable graph differs from published DAG")
    return engine


@torch.inference_mode()
def benchmark(asset, contexts, output, *, engine=None, model_path=None):
    target = Asset(asset)
    config = target.config
    model = config['model']
    hardware = config['hardware']
    batch = config['batch']
    checkpoint = resolve_checkpoint(model_path) if model_path is not None else target.checkpoint
    spec = ModelSpec.from_checkpoint(checkpoint)
    accounting = config['accounting']
    fixtures = load_inputs(asset)
    references = reference_logits(asset / "baselines")
    contexts = contexts or config['contexts']
    gpu = torch.cuda.get_device_name()
    write_report = engine is None
    if engine is None:
        engine = load_engine(target, checkpoint)
    queues = engine.prepare()
    output.mkdir(parents=True, exist_ok=False)
    args = argparse.Namespace(model=checkpoint, spec=spec, out=output, reps=31)
    numerical = config['numerical']
    require_finite = bool(numerical.get('require_finite', True))
    require_top1 = bool(numerical.get('require_top1', numerical.get('top1_required', True)))
    results = []
    for context in contexts:
        fixture = fixtures[str(context)]
        engine.prefill(fixture['prompts'])
        tokens = torch.tensor(fixture['tokens'], device='cuda')

        def forward():
            engine.bufs.hidden.copy_(engine.embed[tokens])
            engine.run(queues=queues)

        forward()
        expected = engine.bufs.logits.clone()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            forward()

        def replay(captured=captured):
            captured.replay()
            return engine.bufs.logits

        samples = []
        for rnd in range(5):
            measure(replay, expected, args, samples, context, rnd)
        stats = numerical_stats(expected.cpu(), references[context])
        medians = [row['median_us'] for row in samples]
        latency = statistics.median(medians)
        size = useful_bytes(accounting, context, batch)
        results.append(dict(context=context, batch=batch, gpu_decode_us=latency,
                            round_medians_us=medians, samples_us=[r['samples_us'] for r in samples],
                            logical_bytes=size, mbu=mbu(accounting, context, latency, accounting['bandwidth_gbps'], batch),
                            replay_exact=True, numerics=stats,
                            top1_matches=sum(r['top1_match'] for r in stats['requests']),
                            numerical_pass=((not require_finite or stats['finite'])
                                            and stats['cosine'] >= numerical['cosine_min']
                                            and (not require_top1 or stats['top1_match'])),
                            generation_ttft_us=None, generation_tpot_us=None))
        del replay, captured
    if not write_report:
        return results
    driver = subprocess.check_output(
        ['nvidia-smi', '-i', '0', '--query-gpu=driver_version', '--format=csv,noheader'],
        text=True).strip()
    result = dict(engine="megakernel", driver=driver, bandwidth_gbps=config['accounting']['bandwidth_gbps'],
                  configuration=dict(contexts=contexts, max_seq=config['max_seq'], precision=config['precision'],
                                     workers=config['workers'], rounds=5, reps=31, warmup=10),
                  model=model, hardware=hardware, gpu=gpu, batch=batch, scope=SCOPE,
                  inputs='baselines/inputs.json', hf_reference='baselines/hf_reference.pt.gz',
                  plan='plan.json', trace='off', torch=torch.__version__, cuda=torch.version.cuda,
                  cutlass_dsl=metadata.version('nvidia-cutlass-dsl'), transformers=metadata.version('transformers'),
                  measurement_date=date.today().isoformat(), results=results)
    (output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


def plan_evaluator(asset, model_path, cfg):
    """Measure queue candidates against the first plan on the same loaded weights."""
    from tempfile import TemporaryDirectory
    from megakernel_models.metrics import relative_score

    engine = load_engine(Asset(asset), model_path)
    baseline = {}

    def evaluate(queues):
        engine.use_plan(queues=queues)
        with TemporaryDirectory() as work:
            rows = benchmark(asset, cfg["contexts"], Path(work) / "run", engine=engine, model_path=model_path)
        if not all(row["numerical_pass"] for row in rows):
            raise ValueError("candidate failed the published numerical checks")
        cases = [dict(context=row["context"], candidate_gpu_decode_us=row["gpu_decode_us"],
                      baseline_gpu_decode_us=baseline.setdefault(row["context"], row["gpu_decode_us"]))
                 for row in rows]
        return dict(score=relative_score(cases), cases=cases)

    return evaluate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', required=True, type=Path)
    parser.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--contexts', type=int, nargs='+',
                        choices=[16, 128, 1024, 8192])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    benchmark(args.asset, args.contexts, args.output, model_path=args.model)
