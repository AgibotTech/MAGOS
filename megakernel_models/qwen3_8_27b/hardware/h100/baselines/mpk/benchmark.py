"""Measure a whole, fixed-position MPK decode from the published H100 fixtures."""
from agent.paths import local_runtime

local_runtime()

import argparse
import json
import os
from pathlib import Path

from megakernel_models.baselines.h100 import common
from megakernel_models.engine import load_model
from megakernel_models.qwen3_8_27b.config import check_text_only
import torch
import yaml
from mirage.mpk.models.qwen3_5 import rope
from .decode import Decode


def prefill(model, prompts):
    histories = []
    for prompt in prompts:
        ids = torch.as_tensor([prompt], dtype=torch.long, device='cuda')
        cache = model.model(input_ids=ids, use_cache=True).past_key_values
        layers = []
        for block, layer in zip(model.model.layers, cache.layers, strict=True):
            if block.block_type == 'linear_attention':
                # HF keeps [channel, tap] and [head, key, value]; MPK keeps
                # the last three inputs in [tap, channel] and a value-major state.
                taps = block.linear_attn.conv_kernel_size - 1
                a = layer.conv_states[0][0, :, -taps:].T
                b = layer.recurrent_states[0][0].transpose(-1, -2)
            else:
                a = rope.permute_head_dim(layer.keys[0].transpose(0, 1))
                b = layer.values[0].transpose(0, 1)
            layers.append((a.contiguous().cpu(), b.contiguous().cpu()))
        histories.append(layers)
        del cache
    return histories


def measure_context(args, engine, context, fx, histories):
    engine.set_context(context, fx['tokens'], histories)
    # Only the fixed destination row of KV can be overwritten by a decode.
    mutable = [t for pair in engine.states.values() for t in pair]
    for pair in engine.kv.values():
        for tensor in pair:
            dest = tensor.view(engine.batch, engine.seq, *tensor.shape[2:])[:, context]
            dest.zero_()
            mutable.append(dest)
    saved = common.Snapshot(mutable)
    engine.pk()
    torch.cuda.synchronize()
    first = engine.logits.cpu()
    post_state = [t.cpu() for t in mutable]
    saved.restore()
    engine.pk()
    torch.cuda.synchronize()
    replay = torch.equal(first, engine.logits.cpu())
    state_replay = all(torch.equal(t.cpu(), previous) for t, previous in zip(mutable, post_state))
    del post_state
    if not replay or not state_replay or not torch.isfinite(first).all():
        stats = common.numerical_stats(first, fx['reference'])
        common.write(args.output / f'failure_context{context}.json',
                     dict(context=context, replay_exact=replay, state_replay_exact=state_replay, numerics=stats))
        raise RuntimeError(f'Invalid fixed-state decode at context {context}: {stats}')
    rows = []
    for rnd in range(args.rounds):
        for _ in range(args.warmup):
            saved.restore()
            engine.pk()
        torch.cuda.synchronize()
        pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(args.reps)]
        stream = torch.cuda.current_stream()
        for begin, end in pairs:
            # Instantiate the CUDA handles before handing them to the launcher.
            begin.record(stream)
            end.record(stream)
            saved.restore()
            engine.pk.launch_func(stream.cuda_stream, begin.cuda_event, end.cuda_event)
        torch.cuda.synchronize()
        samples = [begin.elapsed_time(end) * 1000 for begin, end in pairs]
        rows.append(common.record(args, 'mpk', engine.batch, context, rnd, samples,
                                  engine.logits, fx, state_replay_exact=state_replay,
                                  replay_exact=torch.equal(first, engine.logits.cpu())))
    return rows


@torch.inference_mode()
def run(args):
    batch, = args.batches
    config = common.metadata(args, 'mirage-project', implementation='Mirage Persistent Kernel',
                             source_revision='345e41322610ae6cf46801b379adcef9270e288c')
    config['engine'] = 'mpk'
    asset = common.ASSETS / f'batch{batch}'
    accounting = yaml.safe_load((asset / 'config.yaml').read_text())['accounting']
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if free_bytes < accounting['weight_bytes']:
        failure = dict(model=common.ASSETS.parents[1].name, hardware=common.HARDWARE, engine='mpk',
                       batch=batch, contexts=list(args.contexts),
                       source_revision=config['source_revision'],
                       status='insufficient_device_memory', gpu=config['gpu'],
                       free_bytes=free_bytes, total_bytes=total_bytes,
                       decode_weight_bytes=accounting['weight_bytes'], results=[])
        common.write(args.output / 'results.json', failure)
        raise RuntimeError(f"Single-GPU BF16 weights alone require {accounting['weight_bytes']:,} "
                           f"bytes; CUDA reports {free_bytes:,} bytes free")
    model, _ = load_model(args.model, validate=check_text_only)
    fixtures = {c: common.fixture(batch, c) for c in args.contexts}
    histories = {c: prefill(model, fx['prompts']) for c, fx in fixtures.items()}
    model.cpu()
    torch.cuda.empty_cache()
    # A fixed allocation and graph cover all four contexts, including short-only reruns.
    engine = Decode(model, batch, max(common.CONTEXTS))
    config.update(workers=engine.pk.num_workers, schedulers=engine.pk.num_local_schedulers,
                  page_tokens=engine.page, mode=engine.pk.mode)
    del model
    graph_dir = args.output / 'graph'
    graph_dir.mkdir()
    # MPK's online launcher also materializes files relative to its working directory.
    os.chdir(graph_dir)
    engine.pk.compile(output_dir=str(graph_dir))
    rows = []
    try:
        for ctx in args.contexts:
            rows.extend(measure_context(args, engine, ctx, fixtures[ctx], histories.pop(ctx)))
    finally:
        engine.pk.finalize()
    summary = common.summarize(args, config, rows, batch)
    published = {}
    for name, path in [('magos', 'results.json'), ('vllm', 'baselines/vllm.json'), ('sglang', 'baselines/sglang.json')]:
        existing = json.loads((asset / path).read_text())
        published[name] = {r['context']: r['gpu_decode_us'] for r in existing['results']}
    for point in summary['results']:
        c = point['context']
        comparison = {name: latency[c] for name, latency in published.items()}
        point['comparison'] = {
            key: dict(gpu_decode_us=us,
                      mbu=point['logical_bytes'] / (us * accounting['bandwidth_gbps'] * 1000),
                      throughput_ratio_mpk_over_engine=us / point['gpu_decode_us'])
            for key, us in comparison.items()
        }
        rounds = [r for r in rows if r['context'] == c]
        point['state_replay_exact'] = all(r['state_replay_exact'] for r in rounds)
    common.write(args.output / 'results.json', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=str, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batches', type=int, nargs=1, required=True, choices=common.BATCHES)
    p.add_argument('--contexts', nargs='+', type=int, choices=common.CONTEXTS, default=common.CONTEXTS)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--reps', type=int, default=9)
    p.add_argument('--warmup', type=int, default=3)
    args = p.parse_args()
    args.output = args.output.resolve()
    run(args)


if __name__ == '__main__':
    main()
