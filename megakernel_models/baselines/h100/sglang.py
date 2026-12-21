"""Native SGLang hybrid full-logits graph; fixed state restored before each replay."""
import argparse
import os

from megakernel_models.metrics import numerical_stats
from .common import HARDWARE, Snapshot, finish, fixture, measure, metadata, parser, record, telemetry, write


def main():
    p = parser('sglang')
    p.add_argument('--attention', default='fa3')
    p.add_argument('--linear', default='triton')
    p.add_argument('--linear-prefill', default='triton')
    p.add_argument('--gemm', default='auto')
    p.add_argument('--compile-mode', choices=['default', 'max-autotune-no-cudagraphs'], default='max-autotune-no-cudagraphs')
    p.add_argument('--pdl', action=argparse.BooleanOptionalAction, default=True,
                   help='SGLang JIT programmatic dependent launches')
    p.add_argument('--qk-compile-guard', action='store_true',
                   help='Disable PDL in fused QK-norm+RoPE kernels during Dynamo tracing')
    p.add_argument('--audit-state-pool', action='store_true', help='Diagnostic only: compare mutations across every state slot')
    a = p.parse_args()
    os.environ['SGLANG_TORCH_COMPILE_MODE'] = a.compile_mode
    from .compat import install_sglang_compile_compat
    compatibility_modules = install_sglang_compile_compat(pdl=a.pdl, qk_compile_guard=a.qk_compile_guard)
    import torch
    import sglang.benchmark.one_batch as bench
    from sglang.srt.server_args import ServerArgs, PortArgs
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config, get_bf16_gemm_backend
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    config = metadata(a, 'sglang',
                      compatibility='non-PDL single-stream compile guards; native GDN decode outside Inductor; full CUDA graph capture',
                      compatibility_source=compatibility_modules)
    capture_batches = a.capture_batches or a.batches
    if not set(a.batches).issubset(capture_batches):
        p.error('--capture-batches must include every measured batch')
    maxb = max(capture_batches)
    sa = ServerArgs(model_path=str(a.model), dtype='bfloat16', kv_cache_dtype='bf16',
        tp_size=1, max_running_requests=maxb, max_total_tokens=maxb * 9216,
        context_length=9216, mem_fraction_static=a.memory_fraction,
        attention_backend=a.attention, linear_attn_decode_backend=a.linear,
        linear_attn_prefill_backend=a.linear_prefill, mamba_ssm_dtype='float32',
        max_mamba_cache_size=maxb + 4, bf16_gemm_backend=a.gemm,
        enable_torch_compile=a.compile, torch_compile_max_bs=maxb,
        cuda_graph_backend_decode='full', cuda_graph_bs_decode=capture_batches,
        cuda_graph_max_bs_decode=maxb, disable_cuda_graph=not a.graph,
        disable_prefill_cuda_graph=True, disable_radix_cache=True,
        disable_overlap_schedule=True, random_seed=20261118,
        language_only=a.spec.is_multimodal)
    _set_envs_and_config(sa)
    initialize_moe_config(sa)
    initialize_fp8_gemm_config(sa)
    initialize_fp4_gemm_config(sa)
    initialize_bf16_gemm_config(sa)
    wrapped, tokenizer = bench.load_model(sa, PortArgs.init_new(sa), 0, 0)
    runner = wrapped.torch_runner
    gr = runner.decode_cuda_graph_runner
    assert runner.model_config.dtype == torch.bfloat16
    assert runner.kv_cache_dtype == torch.bfloat16
    if a.graph:
        assert gr is not None and type(gr.backend).__name__ == 'FullCudaGraphBackend'
        if a.compile:
            assert gr.enable_torch_compile and all(b in gr.compile_bs for b in capture_batches)
    state = runner.req_to_token_pool.mamba_pool.mamba_cache
    assert state.temporal.dtype == torch.float32
    assert all(t.dtype == torch.bfloat16 for t in state.conv)
    config.update(actual_attention=type(runner.attn_backend).__name__,
                  actual_full_attention=type(runner.attn_backend.full_attn_backend).__name__,
                  actual_linear_attention=type(runner.attn_backend.linear_attn_backend).__name__,
                  actual_linear_decode_kernel=type(runner.attn_backend.linear_attn_backend.kernel_dispatcher.decode_kernel).__name__,
                  actual_linear_prefill_kernel=type(runner.attn_backend.linear_attn_backend.kernel_dispatcher.extend_kernel).__name__,
                  actual_gemm=get_bf16_gemm_backend().value,
                  graph_backend=type(gr.backend).__name__ if gr else None,
                  compile_bs=list(gr.compile_bs) if gr else [])
    if a.compile:
        from torch._dynamo.utils import counters
        config['compiler_counters'] = {k: dict(v) for k, v in counters.items()}
        config['compile_boundary'] = 'native mutable GDN decode; Inductor compiles surrounding projections/norm/MLP; full native CUDA Graph captures all CUDA operators'
        assert counters['stats']['unique_graphs'] > 0, 'No compiled graph observed'
    expected_linear = {'triton': 'TritonGDNKernel', 'flashinfer': 'FlashInferGDNKernel', 'cutedsl': 'CuteDSLGDNKernel'}
    assert config['actual_linear_decode_kernel'] == expected_linear[a.linear]
    assert config['actual_linear_prefill_kernel'] == expected_linear[a.linear_prefill]
    write(a.output / 'run.json', config)
    rows = []
    with torch.inference_mode():
        for b in a.batches:
            for c in a.contexts:
                fx = fixture(b, c)
                wrapped.clear()
                reqs = bench.prepare_synthetic_inputs_for_latency_test(b, c, fx['prompts'])
                # On an 80 GB card, bound prefill activations independently of the
                # decode batch. Each request keeps its original KV and GDN slot.
                group_size = max(1, 8192 // c) if HARDWARE == 'h100' else b
                _, prefill_logits, batch = wrapped.extend(reqs[:group_size])
                for offset in range(group_size, b, group_size):
                    _, logits, other = wrapped.extend(reqs[offset:offset + group_size])
                    batch.merge_batch(other)
                    prefill_logits = torch.cat((prefill_logits, logits))
                slots = sorted(int(r.mamba_pool_idx) for r in reqs)
                # The allocator hands a fresh batch contiguous slots after clear().
                assert slots == list(range(slots[0], slots[0] + b)), slots
                tensors = [t.narrow(1, slots[0], b) for t in [*state.conv, state.temporal]]
                initial = Snapshot(tensors)
                pool_before = Snapshot([*state.conv, state.temporal]) if a.audit_state_pool else None
                batch.input_ids = torch.tensor(fx['tokens'], dtype=torch.int64, device='cuda')
                batch.prepare_for_decode()
                bench._maybe_prepare_mlp_sync_batch(batch, runner)
                fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
                assert fb.positions.cpu().tolist() == [c] * b
                assert fb.seq_lens.cpu().tolist() == [c + 1] * b
                assert fb.input_ids.cpu().tolist() == fx['tokens']
                result = runner.forward(fb)
                expected = result.logits_output.next_token_logits.clone()
                post = Snapshot(tensors)
                pool_post = Snapshot([*state.conv, state.temporal]) if a.audit_state_pool else None
                if a.graph:
                    assert result.can_run_graph
                    graph = gr.backend._graphs[gr._replay_graph_key]
                    output = gr.backend._outputs[gr._replay_graph_key]
                    fn = graph.replay
                    get_logits = lambda: output.next_token_logits
                else:
                    latest = [result]
                    def fn(fb=fb):
                        latest[0] = runner.forward(fb)
                    get_logits = lambda: latest[0].logits_output.next_token_logits
                initial.restore()
                fn()
                torch.cuda.synchronize()
                if not torch.equal(expected, get_logits()) or not post.equals():
                    def state_error(t, s):
                        finite = bool(torch.isfinite(t).all() and torch.isfinite(s).all())
                        return dict(shape=list(t.shape), dtype=str(t.dtype), exact=torch.equal(t, s),
                                    finite=finite, max_abs=float((t.float()-s.float()).abs().max()) if finite else None)
                    diagnostic = dict(batch=b, context=c,
                        prefill_logits_finite=bool(torch.isfinite(prefill_logits).all()),
                        prefill_state_finite=[bool(torch.isfinite(t).all()) for t in initial.saved],
                        replay_vs_native=numerical_stats(get_logits(), expected),
                        native_vs_hf=numerical_stats(expected.cpu(), fx['reference']),
                        replay_vs_hf=numerical_stats(get_logits().cpu(), fx['reference']),
                        state=[state_error(t, s) for t, s in zip(post.targets, post.saved)])
                    if pool_before is not None:
                        def changed_slots(xs, ys):
                            return [(x != y).reshape(x.shape[0], x.shape[1], -1).any(-1).nonzero().cpu().tolist()
                                    for x, y in zip(xs, ys)]
                        diagnostic['active_slots'] = slots
                        diagnostic['native_changed_layer_slots'] = changed_slots(pool_before.saved, pool_post.saved)
                        diagnostic['replay_diff_layer_slots'] = changed_slots(pool_post.saved, pool_post.targets)
                        diagnostic['nonfinite_small_parameters'] = [n for n, t in runner.model.named_parameters()
                            if t.numel() < 1000000 and not bool(torch.isfinite(t).all())]
                        diagnostic['prefill_nonfinite_layer_rows'] = [
                            (~torch.isfinite(t).reshape(t.shape[0], t.shape[1], -1).all(-1)).nonzero().cpu().tolist()
                            for t in initial.saved]
                    write(a.output / 'replay_diagnostic.json', diagnostic)
                    torch.save(dict(prefill=prefill_logits.cpu(), native=expected.cpu(), replay=get_logits().cpu()), a.output / 'replay_diagnostic.pt')
                assert torch.equal(expected, get_logits()), 'Restored replay changed logits'
                assert post.equals(), 'Restored replay changed recurrent/conv output state'
                for rnd in range(a.rounds):
                    before = telemetry()
                    samples = measure(fn, initial.restore, warmup=a.warmup, reps=a.reps)
                    exact = torch.equal(expected, get_logits())
                    assert exact and post.equals(), 'Fixed-state replay drift'
                    rows.append(record(a, 'sglang', b, c, rnd, samples, get_logits(), fx,
                        replay_exact=exact, post_state_exact=True, restored_bytes=initial.bytes,
                        native_graph_includes_lm_head=True, graph=a.graph,
                        telemetry_before=before, telemetry_after=telemetry()))
                del fn, initial, post, expected, fb, batch, reqs
    finish(a, config, rows)


if __name__ == '__main__':
    main()
