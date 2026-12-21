"""SGLang compiled batch decode through the native full-logits CUDA graph."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import statistics
import subprocess
import time
import warnings

from megakernel_models.baselines import repo_relative
from .common import CONTEXTS, batch_inputs, prepare_output, summarize_output


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def gpu_telemetry():
    fields = 'driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used'
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=' + fields, '--format=csv,noheader,nounits'],
        capture_output=True, text=True,
    )
    return dict(
        fields=fields.split(','), rows=result.stdout.strip().splitlines(),
        returncode=result.returncode, unix_ns=time.time_ns(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=str, required=True)
    p.add_argument('--input-tokens', type=Path, required=True)
    p.add_argument('--output', '--out', dest='out', type=Path, required=True)
    p.add_argument('--contexts', type=int, nargs='+', default=list(CONTEXTS))
    p.add_argument('--backend', default='flashinfer')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--fused-qk-norm-rope', action=argparse.BooleanOptionalAction, default=None,
                   help='Enable fused QK-norm+RoPE (defaults to ModelSpec.qk_norm)')
    p.add_argument('--torch-compile', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--bf16-gemm-backend', default=None, help='auto/cutedsl/torch; None keeps engine default')
    p.add_argument('--max-model-len', type=int, default=9216)
    p.add_argument('--mem-fraction-static', type=float, default=.5)
    p.add_argument('--serial-prefill', action='store_true',
                   help='Prefill each request separately and merge into one decode batch')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--reps', type=int, default=31)
    a = p.parse_args()
    prepare_output(a)
    if a.fused_qk_norm_rope is None:
        a.fused_qk_norm_rope = a.spec.qk_norm
    import torch
    import sglang.benchmark.one_batch as bench
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.server_args import ServerArgs, PortArgs
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.quantization.unquant import get_bf16_gemm_backend, initialize_bf16_gemm_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    torch.set_num_threads(8)
    torch.manual_seed(20261027)
    version = importlib.metadata.version('sglang')
    if version.split('+', 1)[0] != '0.5.18':
        warnings.warn(f'Expected pinned sglang 0.5.18, found {version}; proceeding anyway', RuntimeWarning, stacklevel=1)
    if a.batch < 1:
        p.error('batch must be positive')
    args = ServerArgs(
        model_path=str(a.model), dtype='bfloat16', kv_cache_dtype='bf16',
        tp_size=1, max_running_requests=a.batch, max_total_tokens=a.batch * a.max_model_len,
        context_length=a.max_model_len, mem_fraction_static=a.mem_fraction_static,
        attention_backend=a.backend, enable_torch_compile=a.torch_compile, torch_compile_max_bs=a.batch,
        cuda_graph_backend_decode='full', cuda_graph_bs_decode=[a.batch], cuda_graph_max_bs_decode=a.batch,
        disable_prefill_cuda_graph=True, disable_radix_cache=True,
        disable_overlap_schedule=True, random_seed=20261027,
        enable_fused_qk_norm_rope=a.fused_qk_norm_rope,
        **({} if a.bf16_gemm_backend is None else dict(bf16_gemm_backend=a.bf16_gemm_backend)),
    )
    _set_envs_and_config(args)
    initialize_bf16_gemm_config(args)
    initialize_moe_config(args)
    initialize_fp8_gemm_config(args)
    initialize_fp4_gemm_config(args)
    wrapped, _ = bench.load_model(args, PortArgs.init_new(args), 0, 0)
    runner = wrapped.torch_runner
    graph_runner = runner.decode_cuda_graph_runner
    assert graph_runner is not None
    if a.torch_compile:
        assert graph_runner.enable_torch_compile and a.batch in graph_runner.compile_bs
    assert str(runner.kv_cache_dtype) == 'torch.bfloat16', runner.kv_cache_dtype
    assert str(runner.model_config.dtype) == 'torch.bfloat16'
    assert type(graph_runner.backend).__name__ == 'FullCudaGraphBackend'
    run_config = dict(
        engine='sglang', version=version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), model=repo_relative(a.model), dtype='bfloat16', batch_size=a.batch,
        contexts=a.contexts, attention_backend=type(runner.attn_backend).__name__,
        compile=a.torch_compile, full_cuda_graph=True, fused_qk_norm_rope=a.fused_qk_norm_rope,
        bf16_gemm_backend=a.bf16_gemm_backend, resolved_bf16_gemm_backend=get_bf16_gemm_backend().value,
        max_model_len=a.max_model_len,
        mem_fraction_static=a.mem_fraction_static, serial_prefill=a.serial_prefill,
        scope='fixed_position_gpu_decode_to_full_logits; excludes prefill, sampling, CPU scheduler',
    )
    save(a.out / 'run.json', run_config)
    input_tokens = json.loads(a.input_tokens.read_text())
    rows = []
    rng = random.Random(20261027)
    with torch.inference_mode():
        for rnd in range(a.rounds):
            order = list(a.contexts)
            rng.shuffle(order)
            for pos in order:
                telemetry_before = gpu_telemetry()
                prompts, tokens = batch_inputs(input_tokens, pos, a.batch)
                wrapped.clear()
                reqs = bench.prepare_synthetic_inputs_for_latency_test(a.batch, pos, prompts)
                if a.serial_prefill:
                    _, _, batch = wrapped.extend(reqs[:1])
                    for req in reqs[1:]:
                        _, _, part = wrapped.extend([req])
                        batch.merge_batch(part)
                else:
                    _, _, batch = wrapped.extend(reqs)
                batch.input_ids = torch.tensor(tokens, dtype=torch.int64, device='cuda')
                batch.prepare_for_decode()
                bench._maybe_prepare_mlp_sync_batch(batch, runner)
                fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
                result = runner.forward(fb)
                assert result.can_run_graph, 'decode fell back to eager'
                actual_seq_lens = fb.seq_lens.cpu().tolist()
                actual_positions = fb.positions.cpu().tolist()
                assert actual_seq_lens == [pos + 1] * a.batch and actual_positions == [pos] * a.batch, (
                    actual_seq_lens, actual_positions,
                )
                graph = graph_runner.backend._graphs[graph_runner._replay_graph_key]
                output = graph_runner.backend._outputs[graph_runner._replay_graph_key]
                before = output.next_token_logits.clone()
                for _ in range(10):
                    graph.replay()
                torch.cuda.synchronize()
                starts = [torch.cuda.Event(enable_timing=True) for _ in range(a.reps)]
                ends = [torch.cuda.Event(enable_timing=True) for _ in range(a.reps)]
                for begin, end in zip(starts, ends):
                    begin.record()
                    graph.replay()
                    end.record()
                torch.cuda.synchronize()
                samples = [b.elapsed_time(e) * 1000 for b, e in zip(starts, ends)]
                slope_order = [16, 80]
                rng.shuffle(slope_order)
                slope_totals = {}
                for count in slope_order:
                    torch.cuda.synchronize()
                    tic = time.perf_counter()
                    for _ in range(count):
                        graph.replay()
                    torch.cuda.synchronize()
                    slope_totals[count] = (time.perf_counter() - tic) * 1e6
                slope_us = (slope_totals[80] - slope_totals[16]) / 64
                logits = output.next_token_logits
                assert logits.shape == torch.Size([a.batch, a.spec.vocab]), logits.shape
                if rnd == 0:
                    torch.save(logits.detach().cpu(), a.out / f'logits_context{pos}.pt')
                same = torch.equal(before, logits)
                assert same, 'fixed-position replay changed logits'
                assert torch.isfinite(logits).all().item()
                row = dict(
                    round=rnd, context=pos, context_order=order, samples_us=samples,
                    median_us=statistics.median(samples), min_us=min(samples), max_us=max(samples),
                    slope_replay_order=slope_order, slope_total_us=slope_totals, slope_us=slope_us,
                    next_token=[int(x) for x in logits.argmax(dim=-1).tolist()], decode_input_token=tokens,
                    batch=a.batch, prompt_ids=prompts,
                    shape_key=str(graph_runner._replay_graph_key), logits_shape=list(logits.shape),
                    replay_logits_exact=same, finite=True, can_run_graph=result.can_run_graph,
                    seq_lens=actual_seq_lens, positions=actual_positions,
                    telemetry_before=telemetry_before, telemetry_after=gpu_telemetry(),
                )
                rows.append(row)
                with (a.out / 'raw_samples.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print('SGLANG_FIXED_DECODE', rnd, pos, round(row['median_us'], 3), 'us', flush=True)
                save(a.out / 'progress.json', dict(completed=len(rows), target=a.rounds * len(a.contexts), last=row))
    summarize_output(a, run_config, rows)


if __name__ == '__main__':
    main()
