"""Fixed-position batch-eight decode using Mirage's native PTX tasks on RTX 4090D and RTX 5090."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import yaml

from megakernel_models import inputs as load_inputs, load_safetensors
from megakernel_models.baselines import repo_relative
from megakernel_models.config import resolve_checkpoint
from megakernel_models.engine import prefill_shared
from megakernel_models.metrics import reference_logits, batch_stats, mbu, useful_bytes
from megakernel_models.spec import ModelSpec
from agent.paths import local_runtime

local_runtime()

import torch  # noqa: E402
from mirage.mpk.persistent_kernel import PersistentKernel  # noqa: E402
from transformers import __version__ as transformers_version  # noqa: E402
from megakernel_models.buffers import text_model  # noqa: E402

BATCH = 8
PAGE = 256
BLOCK = (128, 1, 1)
TILE = 64


def build_graph(pk, model, keys, values):
    """Build the dense MPK decoder graph bound to the loaded checkpoint tensors."""
    spec = ModelSpec.from_hf_model(model)
    tm = text_model(model)
    hidden = spec.hidden
    q_width = spec.heads * spec.head_dim
    kv_heads = spec.kv_heads
    qkv_width = q_width + 2 * kv_heads * spec.head_dim
    ffn = spec.inter

    def activation(name, width):
        return pk.attach_input(torch.empty((BATCH, width), device='cuda', dtype=torch.bfloat16), name)

    def project(x, weight, out, residual=None):
        assert out.dim(1) % TILE == 0 and weight.dim(1) % 128 == 0
        args = dict(input=x, weight=weight, output=out, grid_dim=(out.dim(1) // TILE, 1, 1), block_dim=BLOCK)
        if residual is None:
            pk.linear_layer(**args)
        else:
            pk.linear_with_residual_layer(**args, residual=residual)

    def norm(x, weight, out):
        pk.rmsnorm_layer(x, weight, out, (BATCH, 1, 1), BLOCK, eps=spec.eps)

    positions = torch.arange(pk.max_seq_length, device='cuda')[None]
    cos, sin = tm.rotary_emb(tm.embed_tokens.weight, positions)
    cos = pk.attach_input(cos[0].contiguous(), 'rope_cos')
    sin = pk.attach_input(sin[0].contiguous(), 'rope_sin')
    normalized = activation('normalized', hidden)
    qkv = activation('qkv', qkv_width)
    attn_out = activation('attention', q_width)
    post_attn = activation('post_attention', hidden)
    gate_up = activation('gate_up', 2 * ffn)
    swiglu = activation('swiglu', ffn)
    post_mlp = activation('post_mlp', hidden)
    x = activation('embedding', hidden)
    pk.embed_layer(
        pk.attach_input(pk.meta_tensors['input_tokens'], 'input_ids'),
        pk.attach_input(tm.embed_tokens.weight, 'embedding_weight'),
        x,
        (1, 1, 1),
        BLOCK,
        input_source=1,
    )

    use_qk_norm = spec.qk_norm
    # The paged-attention ABI expects both pointers even when QK norm is disabled.
    dummy = pk.attach_input(torch.ones(spec.head_dim, device='cuda', dtype=torch.bfloat16), 'unused_norm')
    for i, layer in enumerate(tm.layers):

        def bind(tensor, name):
            return pk.attach_input(tensor, f'layer_{i}_{name}')

        attn, mlp = layer.self_attn, layer.mlp
        qkv_weight = pk.fuse_tensors(
            [bind(attn.q_proj.weight, 'q'), bind(attn.k_proj.weight, 'k'), bind(attn.v_proj.weight, 'v')],
            0,
            kv_heads,
            f'qkv_{i}',
        )
        gate_up_weight = pk.fuse_tensors(
            [bind(mlp.gate_proj.weight, 'gate'), bind(mlp.up_proj.weight, 'up')], 0, ffn // TILE, f'gate_up_{i}'
        )
        norm(x, bind(layer.input_layernorm.weight, 'input_norm'), normalized)
        project(normalized, qkv_weight, qkv)
        pk.paged_attention_layer(
            input=qkv,
            k_cache=bind(keys[i], 'keys'),
            v_cache=bind(values[i], 'values'),
            q_norm=bind(attn.q_norm.weight, 'q_norm') if use_qk_norm else dummy,
            k_norm=bind(attn.k_norm.weight, 'k_norm') if use_qk_norm else dummy,
            enable_qk_norm=use_qk_norm,
            cos_pos_embed=cos,
            sin_pos_embed=sin,
            output=attn_out,
            grid_dim=(BATCH, kv_heads, 1),
            block_dim=BLOCK,
        )
        project(attn_out, bind(attn.o_proj.weight, 'o'), post_attn, x)
        norm(post_attn, bind(layer.post_attention_layernorm.weight, 'post_norm'), normalized)
        project(normalized, gate_up_weight, gate_up)
        pk.silu_mul_layer(gate_up, swiglu, (ffn // TILE, 1, 1), BLOCK)
        project(swiglu, bind(mlp.down_proj.weight, 'down'), post_mlp, post_attn)
        x = post_mlp

    norm(x, pk.attach_input(tm.norm.weight, 'final_norm'), normalized)
    logits = torch.empty((BATCH, spec.vocab), device='cuda', dtype=torch.bfloat16)
    project(normalized, pk.attach_input(model.lm_head.weight, 'lm_head'), pk.attach_input(logits, 'logits'))
    return logits


def runtime(capacity, pages, workers=160, schedulers=40):
    def zeros(shape, dtype=torch.int32):
        return torch.zeros(shape, dtype=dtype, device='cuda')

    meta = dict(
        tokens=zeros((BATCH, capacity), torch.int64),
        step=zeros(BATCH),
        input_tokens=zeros((BATCH, 1), torch.int64),
        output_tokens=zeros((BATCH, 1), torch.int64),
        prompt_lengths=zeros(BATCH),
        num_new_tokens=zeros(BATCH),
        qo_indptr_buffer=torch.arange(BATCH + 1, dtype=torch.int32, device='cuda'),
        paged_kv_indptr_buffer=zeros(BATCH + 1),
        paged_kv_indices_buffer=zeros(BATCH * pages),
        paged_kv_last_page_len_buffer=zeros(BATCH),
    )
    return PersistentKernel(
        mode='online_notoken',
        world_size=1,
        mpi_rank=0,
        num_workers=workers,
        num_local_schedulers=schedulers,
        num_remote_schedulers=0,
        max_seq_length=capacity,
        max_num_batched_requests=BATCH,
        max_num_batched_tokens=BATCH,
        max_tokens_per_request=1,
        max_num_pages=BATCH * pages,
        page_size=PAGE,
        meta_tensors=meta,
        profiler_tensor=None,
        trace_name='',
        spec_decode_config=None,
        use_cutlass_kernel=False,
    )


def prepare(pk, model, caches, fixture, context, cfg):
    """HF writes the eight real prefixes directly into their own disjoint MPK pages."""
    meta = pk.meta_tensors
    pages = pk.max_num_pages // BATCH
    used = context // PAGE + 1
    opts = {'chunk': cfg['prefill_chunk']} if 'prefill_chunk' in cfg else {}
    if len(fixture['prompts']) != BATCH or len(fixture['tokens']) != BATCH:
        raise ValueError('Expected eight requests')
    for r, prompt in enumerate(fixture['prompts']):
        k, v = (cache[:, r * pages : (r + 1) * pages].flatten(1, 2).transpose(1, 2) for cache in caches)
        view = SimpleNamespace(k_cache=k, v_cache=v, pos=meta['step'][r : r + 1])
        prefill_shared(model, view, prompt, **opts)
    meta['input_tokens'][:, 0].copy_(torch.tensor(fixture['tokens'], device='cuda'))
    meta['prompt_lengths'].fill_(context)
    meta['paged_kv_indptr_buffer'].copy_(meta['qo_indptr_buffer'] * used)
    physical_pages = torch.arange(pk.max_num_pages, device='cuda').reshape(BATCH, pages)
    meta['paged_kv_indices_buffer'][: BATCH * used].copy_(physical_pages[:, :used].flatten())
    meta['paged_kv_last_page_len_buffer'].fill_(context % PAGE + 1)


def time_graph(graph, rounds=3, warmup=5, warmup_each_round=False):
    samples = []
    for rnd in range(rounds):
        if rnd == 0 or warmup_each_round:
            for _ in range(warmup):
                graph.replay()
            torch.cuda.synchronize()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(31)]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        samples.append([start.elapsed_time(end) * 1000 for start, end in events])
    return samples


@torch.inference_mode()
def benchmark(asset, output, contexts, model_path=None):
    cfg = yaml.safe_load((asset / 'config.yaml').read_text())
    hardware = cfg['hardware']
    expected_cap = {'rtx4090d': (8, 9), 'rtx5090': (12, 0)}
    cap = torch.cuda.get_device_capability(0)
    if hardware not in expected_cap or cfg['batch'] != BATCH or cap != expected_cap[hardware]:
        raise ValueError(f'Expected {hardware} SM {expected_cap.get(hardware)} batch {BATCH} target, found SM {cap}')
    if hardware == 'rtx4090d':
        from mirage.utils import get_configurations_from_gpu
        workers, schedulers = get_configurations_from_gpu(0)
        rounds, warmup = 5, 10
    else:
        workers, schedulers = 160, 40
        rounds, warmup = 3, 5
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    torch.backends.cuda.enable_cudnn_sdp(False)
    checkpoint = resolve_checkpoint(model_path or cfg['model'])
    model = load_safetensors(
        checkpoint,
        attn_implementation='sdpa',
        device_map='cuda',
    ).eval()
    spec = ModelSpec.from_hf_model(model)
    if spec.is_hybrid:
        raise ValueError(f'Dense MPK baseline does not support hybrid model_type={spec.model_type!r}')
    pages = (cfg['max_seq'] + PAGE - 1) // PAGE
    shape = (spec.layers, BATCH * pages, PAGE, spec.kv_heads, spec.head_dim)
    caches = [torch.empty(shape, dtype=torch.bfloat16, device='cuda') for _ in range(2)]
    pk = runtime(cfg['max_seq'], pages, workers, schedulers)
    logits = build_graph(pk, model, *caches)
    cwd = Path.cwd()
    with TemporaryDirectory() as scratch:
        try:
            os.chdir(scratch)
            pk.compile(output_dir=str(output / 'compiled'))
        finally:
            os.chdir(cwd)
    fixtures = load_inputs(asset)
    reference = reference_logits(asset / "baselines")
    accounting = cfg['accounting']
    device = torch.cuda.get_device_properties(0)
    gpu_uuid = f'GPU-{device.uuid}'
    driver = subprocess.check_output(
        ['nvidia-smi', '-i', gpu_uuid, '--query-gpu=driver_version', '--format=csv,noheader'], text=True
    ).strip()
    report = dict(
        engine='mpk',
        upstream_commit='63af900000d8928a885f7af7889a3448621e18a9',
        model=cfg['model'],
        hardware=cfg['hardware'],
        batch=BATCH,
        gpu=device.name,
        driver=driver,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers_version,
        measurement_date=datetime.now().astimezone().isoformat(),
        bandwidth_gbps=accounting['bandwidth_gbps'],
        configuration=dict(
            active_requests=BATCH,
            active_tokens=BATCH,
            workers=workers,
            scheduler_warps=schedulers,
            page_tokens=PAGE,
            max_seq=cfg['max_seq'],
            max_tokens_per_request=1,
            contexts=contexts,
            weight_dtype='bfloat16',
            kv_dtype='bfloat16',
            use_cutlass_kernel=False,
        ),
        scope='fixed-position CUDA graph from native embedding through full logits, joined scheduler and worker streams, tracing off',
        statistic=f'median of {rounds} round medians, 31 CUDA event samples per round, {warmup} warmups'
                  + (' per round' if hardware == 'rtx4090d' else ''),
        generation_ttft_us=None,
        generation_tpot_us=None,
        inputs='inputs.json',
        hf_reference='hf_reference.pt.gz',
        numerical_requirements=cfg['numerical'],
        reproduce=f'{repo_relative(asset)}/run.sh mpk',
        results=[],
    )
    numerical = cfg['numerical']
    require_finite = bool(numerical.get('require_finite', True))
    require_top1 = bool(numerical.get('require_top1', numerical.get('top1_required', False)))
    graph = None
    for ctx in contexts:
        prepare(pk, model, caches, fixtures[str(ctx)], ctx, cfg)
        if hardware == 'rtx4090d':
            # Check that repeated decode writes only the new KV row of each request.
            prefixes = [cache.reshape(spec.layers, BATCH, pages * PAGE,
                                      spec.kv_heads, spec.head_dim)[:, :, :ctx] for cache in caches]
            history = [prefix.cpu() for prefix in prefixes]
        logits.fill_(float('nan'))
        pk()
        torch.cuda.synchronize()
        eager = logits.clone()
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                pk()
        logits.fill_(float('nan'))
        samples = time_graph(graph, rounds, warmup, warmup_each_round=hardware == 'rtx4090d')
        actual = logits.cpu()
        expected = reference[ctx]
        if actual.shape != expected.shape or actual.shape != (BATCH, spec.vocab):
            raise ValueError(f'Unexpected logits shape at {ctx}')
        torch.save(actual, output / f'logits_context{ctx}.pt')
        stats = batch_stats(actual, expected)
        replay_equal = torch.equal(logits, eager)
        if hardware == 'rtx4090d':
            if not all(torch.equal(prefix.cpu(), saved) for prefix, saved in zip(prefixes, history)):
                raise ValueError(f'MPK modified historical KV at context {ctx}')
            del history
        passed = (
            replay_equal
            and (not require_finite or stats['finite'])
            and stats['cosine'] >= numerical['cosine_min']
            and (not require_top1 or stats['top1_match'])
        )
        round_medians = list(map(median, samples))
        elapsed = median(round_medians)
        report['results'].append(
            dict(
                context=ctx,
                gpu_decode_us=elapsed,
                round_medians_us=round_medians,
                samples_us=samples,
                logical_bytes=useful_bytes(accounting, ctx, BATCH),
                mbu=mbu(accounting, ctx, elapsed, accounting['bandwidth_gbps'], BATCH),
                numerics=stats,
                top1_matches=sum(r['top1_match'] for r in stats['requests']),
                eager_replay_equal=replay_equal,
                numerical_pass=passed,
            )
        )
        if hardware == 'rtx4090d':
            report['results'][-1]['kv_prefix_exact'] = True
        (output / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(cfg['model'], ctx, elapsed, stats['cosine'], passed, flush=True)
    del graph
    pk.finalize()
    if not all(r['numerical_pass'] for r in report['results']):
        raise ValueError(f'Numerical comparison failed. See {output / "results.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', required=True, type=Path)
    parser.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument(
        '--contexts', nargs='+', type=int, choices=(16, 128, 1024, 8192), default=[16, 128, 1024, 8192]
    )
    args = parser.parse_args()
    benchmark(args.asset.resolve(), args.output.resolve(), args.contexts, model_path=args.model)
