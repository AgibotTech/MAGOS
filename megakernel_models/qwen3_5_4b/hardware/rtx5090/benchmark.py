"""Fixed-state Qwen3.5-4B decode with the published asset and shared HF logits.

Hybrid convolution/recurrent state is restored outside every timed replay.
The measured graph includes embedding gather, counter reset and the single VM
kernel. HF prefill and state restoration are excluded from GPU decode time.
"""
import argparse
from datetime import datetime
import gzip
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median, geometric_mean

import yaml

from megakernel_models import Asset, inputs as load_inputs
from megakernel_models.config import resolve_checkpoint
from agent.paths import local_runtime
local_runtime()

import torch

from megakernel_models.baselines import prompt_ids, repo_relative
from megakernel_models.engine import prefill, reference_step
from megakernel_models.metrics import reference_logits, batch_stats, mbu, useful_bytes
from .batch1.engine import DEFAULT_ASSET


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def load_engine(asset, cfg, model_path=None):
    torch.set_num_threads(8)
    torch.backends.cuda.enable_cudnn_sdp(False)
    return Asset(asset).load(model_path, timing="off")


def prepare_reference(asset, engine, cfg):
    """Create one fixed input file and one combined HF reference for this batch."""
    public = asset / 'baselines'
    public.mkdir(parents=True, exist_ok=True)
    if (public / 'inputs.json').exists() or (public / 'hf_reference.pt.gz').exists():
        raise FileExistsError('Reference preparation requires an asset without existing fixtures')
    fixtures, references = {}, {}
    for context in cfg['contexts']:
        ids = prompt_ids(engine.tokenizer, context)
        cache, token = prefill(engine.model, ids)
        references[str(context)] = reference_step(engine.model, cache, token).cpu().unsqueeze(0)
        fixtures[str(context)] = dict(prompts=[ids], tokens=[token])
        print('HF reference', context, token, flush=True)
        del cache
    with gzip.open(public / 'hf_reference.pt.gz', 'wb') as stream:
        torch.save(references, stream)
    write_json(public / 'inputs.json', fixtures)


def accepted(stats, cfg, *, continuous=False):
    numerical = cfg['numerical']
    require_finite = bool(numerical.get('require_finite', True))
    require_top1 = bool(numerical.get('require_top1', numerical.get('top1_required', False)))
    return bool((not require_finite or stats['finite'])
                and stats['cosine'] >= numerical['cosine_min']
                and (not require_top1
                     or stats['top1_match'] or (continuous and stats['reference_maximum_match'])))


def compare(actual, expected):
    stats = batch_stats(actual, expected)
    # An exact tie is reported separately, never hidden with an epsilon.
    choice = int(actual[0].argmax())
    stats['reference_maximum_match'] = bool(expected[0, choice] == expected[0].max())
    return stats


def check_history(engine, cache, context):
    for slot, layer in enumerate(engine.dims.full_layers):
        source = cache.layers[layer]
        assert torch.equal(engine.bufs.k_cache[slot, :, :context], source.keys[0])
        assert torch.equal(engine.bufs.v_cache[slot, :, :context], source.values[0])


@torch.inference_mode()
def measure(asset, cfg, engine, output=None, contexts=None):
    fixtures = load_inputs(asset)
    references = reference_logits(asset / "baselines")
    results = []
    for context in contexts or cfg['contexts']:
        fixture = fixtures[str(context)]
        assert len(fixture['prompts']) == len(fixture['tokens']) == 1
        cache, _ = prefill(engine.model, fixture['prompts'][0])
        token = fixture['tokens'][0]
        engine.sync_state(cache)
        engine.bufs.pos.fill_(context)
        conv, state = engine.bufs.conv_state.clone(), engine.bufs.rec_state.clone()

        def restore(conv=conv, state=state):
            engine.bufs.conv_state.copy_(conv)
            engine.bufs.rec_state.copy_(state)
            engine.bufs.k_cache[:, :, context].zero_()
            engine.bufs.v_cache[:, :, context].zero_()

        def forward():
            engine.bufs.hidden.copy_(engine.embed[token])
            engine.run()

        restore()
        forward()
        torch.cuda.synchronize()
        first = engine.bufs.logits.clone()
        post_conv, post_state = engine.bufs.conv_state.clone(), engine.bufs.rec_state.clone()
        check_history(engine, cache, context)
        restore()
        forward()
        torch.cuda.synchronize()
        replay_exact = (torch.equal(first, engine.bufs.logits)
                        and torch.equal(post_conv, engine.bufs.conv_state)
                        and torch.equal(post_state, engine.bufs.rec_state))
        assert replay_exact, 'restored decode is not deterministic'
        del first, post_conv, post_state
        restore()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward()
        for _ in range(5):
            restore()
            graph.replay()
        samples = []
        for _ in range(3):
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(11)]
            for start, end in events:
                restore()
                start.record()
                graph.replay()
                end.record()
            torch.cuda.synchronize()
            samples.append([start.elapsed_time(end) * 1000 for start, end in events])
        actual = engine.bufs.logits.detach().cpu().unsqueeze(0)
        expected = references[int(context)]
        if actual.shape != expected.shape:
            raise ValueError('complete [1, vocabulary] logits required')
        stats = compare(actual, expected)
        check_history(engine, cache, context)
        elapsed = median(map(median, samples))
        accounting = cfg['accounting']
        row = dict(context=context, gpu_decode_us=elapsed, samples_us=samples,
                   logical_bytes=useful_bytes(accounting, context),
                   mbu=mbu(accounting, context, elapsed, accounting['bandwidth_gbps']),
                   numerics=stats, numerical_pass=accepted(stats, cfg),
                   restored_replay_exact=replay_exact, historical_kv_unchanged=True)
        results.append(row)
        if output:
            torch.save(actual, output / f'logits_context{context}.pt')
        print('decode', context, elapsed, stats, flush=True)
        del restore, graph, conv, state, cache
    return results


@torch.inference_mode()
def continuous_checks(asset, cfg, engine, steps=8):
    fixtures = load_inputs(asset)
    cases = []
    for context in (16, 8192):
        cache, _ = prefill(engine.model, fixtures[str(context)]['prompts'][0])
        engine.sync_state(cache)
        token = fixtures[str(context)]['tokens'][0]
        rows = []
        for offset in range(steps):
            consumed = token
            actual = engine.step(consumed, context + offset).detach().cpu().unsqueeze(0)
            expected = reference_step(engine.model, cache, consumed, copy=False).cpu().unsqueeze(0)
            stats = compare(actual, expected)
            token = int(actual[0].argmax())
            rows.append(dict(position=context + offset, input_token=consumed, output_token=token,
                             numerics=stats, numerical_pass=accepted(stats, cfg, continuous=True)))
        cases.append(dict(context=context, initial_hf_state_syncs=1, steps=rows,
                          comparison='independent caches on identical consumed tokens; no state resync',
                          numerical_pass=all(row['numerical_pass'] for row in rows)))
        print('continuous', context, cases[-1]['numerical_pass'], flush=True)
    return cases


def plan_evaluator(asset, model_path, cfg):
    engine = load_engine(asset, cfg, model_path)
    baseline = measure(asset, cfg, engine)
    if not all(row['numerical_pass'] for row in baseline):
        raise ValueError('baseline failed numerical validation')

    def evaluate(queues):
        engine.use_plan(queues=queues)
        cases = measure(asset, cfg, engine)
        if not all(row['numerical_pass'] for row in cases):
            raise ValueError('candidate failed numerical validation')
        return dict(score=geometric_mean(c['gpu_decode_us'] / b['gpu_decode_us']
                                         for c, b in zip(cases, baseline, strict=True)), cases=cases)
    return evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, default=DEFAULT_ASSET)
    parser.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-reference', action='store_true')
    parser.add_argument('--contexts', type=int, nargs='+', choices=(16, 128, 1024, 8192))
    parser.add_argument('--skip-continuous', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load((args.asset / 'config.yaml').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    model_path = resolve_checkpoint(args.model) if args.model is not None else None
    engine = load_engine(args.asset, cfg, model_path)
    if args.prepare_reference:
        prepare_reference(args.asset, engine, cfg)
    results = measure(args.asset, cfg, engine, args.output, args.contexts)
    continuous = [] if args.skip_continuous else continuous_checks(args.asset, cfg, engine)
    report = dict(model=cfg['model'], hardware=cfg['hardware'], batch=cfg['batch'], engine='megakernel',
                  measurement_date=datetime.now().astimezone().isoformat(),
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  transformers=version('transformers'), cutlass_dsl=version('nvidia-cutlass-dsl'),
                  checkpoint=repo_relative(model_path or Asset(args.asset).checkpoint), inputs='baselines/inputs.json',
                  hf_reference='baselines/hf_reference.pt.gz', plan='plan.json',
                  scope='fixed-position GPU decode: embedding gather, counters, complete VM; tracing off',
                  excludes=['HF prefill', 'hybrid state restoration', 'sampling', 'CPU scheduling'],
                  statistic='median of three round medians; 11 samples per round; 5 warmups',
                  generation_ttft_us=None, generation_tpot_us=None,
                  results=results, continuous_decode=continuous)
    write_json(args.output / 'results.json', report)
    if not all(r['numerical_pass'] for r in results + continuous):
        raise ValueError(f'Numerical validation failed; see {args.output / "results.json"}')


if __name__ == '__main__':
    main()
