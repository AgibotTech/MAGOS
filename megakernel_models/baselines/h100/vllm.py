"""vLLM MRv2 hybrid probe. Native graph and full-logits measurement graph are distinct."""
import argparse
import inspect
import os
import statistics

from .common import HARDWARE, Snapshot, finish, fixture, measure, metadata, parser, record, telemetry, write


class Probe:
    def __init__(self, runner, args, templates, output_processor):
        import vllm.v1.worker.gpu.model_runner as mr
        self.runner, self.args, self.templates = runner, args, templates
        self.output_processor = output_processor
        self.native_run = runner.cudagraph_manager.run_fullgraph
        self.native_sample = runner.sample
        self.original_context = mr.set_forward_context
        self.armed = None
        self.forward = None
        self.rows = []
        runner.cudagraph_manager.run_fullgraph = self.run_hook
        runner.sample = self.sample_hook
        mr.set_forward_context = self.context_hook

    def close(self):
        import vllm.v1.worker.gpu.model_runner as mr
        self.runner.cudagraph_manager.run_fullgraph = self.native_run
        self.runner.sample = self.native_sample
        mr.set_forward_context = self.original_context

    def prepare(self, frame, template, desc=None):
        batch = frame.f_locals.get('input_batch')
        if self.armed is None or batch is None or batch.has_prefill:
            return
        b, c, fx = self.armed
        if batch.num_reqs != b or batch.num_tokens != b:
            return
        assert batch.positions[:b].cpu().tolist() == [c] * b
        md = frame.f_locals['attn_metadata']
        targets = []
        state_info = []
        for name, layer in self.runner.compilation_config.static_forward_context.items():
            if not hasattr(layer, 'gdn_prefill_backend') or not hasattr(layer, 'kv_cache'):
                continue
            ids = sorted(set(md[name].non_spec_state_indices_tensor[:b].cpu().tolist()))
            assert len(ids) == b and min(ids) >= 0
            torch = __import__('torch')
            assert [t.dtype for t in layer.kv_cache] == [torch.bfloat16, torch.float32], (name, [t.dtype for t in layer.kv_cache])
            for t in layer.kv_cache:
                if ids == list(range(ids[0], ids[0] + b)):
                    targets.append(t.narrow(0, ids[0], b))
                else:
                    targets.extend(t.narrow(0, i, 1) for i in ids)
            state_info.append(dict(layer=name, slots=ids,
                dtypes=[str(t.dtype) for t in layer.kv_cache],
                shapes=[list(t.shape) for t in layer.kv_cache]))
        expected_linear = len(self.args.spec.linear_layers)
        assert len(state_info) == expected_linear, (len(state_info), expected_linear)
        self.initial = Snapshot(targets)
        self.targets = targets
        self.forward = dict(template=template, desc=desc, batch=batch, state_info=state_info)

    def run_hook(self, desc):
        frame = inspect.currentframe().f_back
        try:
            self.prepare(frame, self.templates[desc.num_tokens], desc)
        finally:
            del frame
        return self.native_run(desc)

    def context_hook(self, *args, **kwargs):
        frame = inspect.currentframe().f_back
        try:
            if frame.f_code.co_name == 'execute_model':
                self.prepare(frame, dict(context_args=args, context_kwargs=kwargs,
                                        model_inputs=frame.f_locals['model_inputs']))
        finally:
            del frame
        return self.original_context(*args, **kwargs)

    def sample_hook(self, hidden, batch, grammar):
        if self.armed is not None and self.forward is not None and self.forward['batch'] is batch:
            self.measure(hidden, batch)
        return self.native_sample(hidden, batch, grammar)

    def measure(self, hidden, batch):
        import torch
        from vllm.forward_context import set_forward_context
        b, c, fx = self.armed
        self.armed = None
        states = [self.output_processor.request_states[rid] for rid in batch.req_ids]
        self.measured_req_ids = [s.external_req_id for s in states]
        assert [list(s.prompt_token_ids) for s in states] == fx['prompts'], 'Prompt row order mismatch'
        assert batch.input_ids[:b].cpu().tolist() == fx['tokens'], 'request order/input mismatch'
        indices = batch.logits_indices.clone()
        expected = self.runner.model.compute_logits(hidden[indices]).clone()
        post = Snapshot(self.targets)
        template = self.forward['template']
        copied_hidden = torch.empty_like(hidden)

        def full_forward():
            with set_forward_context(*template['context_args'], **template['context_kwargs']):
                h = self.runner.model(**template['model_inputs'])
            copied_hidden.copy_(h)
            return self.runner.model.compute_logits(copied_hidden[indices])

        for _ in range(3):
            self.initial.restore()
            out = full_forward()
        torch.cuda.synchronize()
        assert torch.equal(expected, out), 'Recaptured forward differs from native'
        assert post.equals(), 'Recaptured state differs from native'
        latest = [out]
        if self.args.graph:
            graph = torch.cuda.CUDAGraph()
            self.initial.restore()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                out = full_forward()
            fn = graph.replay
            get_logits = lambda: out
        else:
            def fn():
                latest[0] = full_forward()
            get_logits = lambda: latest[0]
        self.initial.restore()
        fn()
        torch.cuda.synchronize()
        assert torch.equal(expected, get_logits()) and post.equals()
        for rnd in range(self.args.rounds):
            before = telemetry()
            samples = measure(fn, self.initial.restore, warmup=self.args.warmup, reps=self.args.reps)
            exact = torch.equal(expected, get_logits())
            assert exact and post.equals(), 'Fixed-state replay drift'
            native_samples = None
            if self.args.graph:
                native_graph = self.runner.cudagraph_manager.graphs[self.forward['desc']]
                persistent = self.runner.cudagraph_manager.hidden_states[:b]
                def native_sequence():
                    native_graph.replay()
                    return self.runner.model.compute_logits(persistent[indices])
                native_samples = measure(native_sequence, self.initial.restore,
                                         warmup=2, reps=self.args.reps)
                assert torch.equal(expected, native_sequence_after_restore(self.initial, native_sequence))
            self.rows.append(record(self.args, 'vllm', b, c, rnd, samples, get_logits(), fx,
                replay_exact=exact, post_state_exact=True, restored_bytes=self.initial.bytes,
                native_graph_includes_lm_head=False, graph=self.args.graph,
                full_logits_measurement_graph=self.args.graph,
                native_model_graph_plus_eager_head_us=statistics.median(native_samples) if native_samples else None,
                native_model_graph_plus_eager_head_samples_us=native_samples,
                telemetry_before=before, telemetry_after=telemetry()))
        post.restore()
        del self.initial, self.targets
        self.forward = None


def native_sequence_after_restore(initial, fn):
    initial.restore()
    return fn()


def main():
    p = parser('vllm')
    p.add_argument('--attention', default='FLASH_ATTN')
    p.add_argument('--kv-cache-memory-bytes', type=int, default=argparse.SUPPRESS,
                   help='Explicit per-GPU cache budget in bytes, leaving room for replay snapshots')
    p.add_argument('--flash-attn-version', type=int, choices=[2, 3, 4])
    p.add_argument('--linear-prefill', default='triton')
    p.add_argument('--packed-linear', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--fusion', action=argparse.BooleanOptionalAction, default=None,
                   help='Enable QK-norm+RoPE fusion (defaults to ModelSpec.qk_norm)')
    p.add_argument('--static-autotune', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--max-autotune', action='store_true',
                   help='Also tune dynamic/prefill ranges; vLLM already tunes static decode sizes by default')
    a = p.parse_args()
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    os.environ['VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE'] = '1' if a.static_autotune else '0'
    os.environ['VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE'] = '1' if a.packed_linear else '0'
    from .compat import install_vllm_compile_compat
    compatibility_modules = install_vllm_compile_compat()
    import torch
    from vllm import LLM, SamplingParams
    from vllm import envs as vllm_envs
    from vllm.v1.worker.gpu import cudagraph_utils
    config = metadata(a, 'vllm', compatibility='contiguous MRoPE input at compiled model boundary',
                      compatibility_source=compatibility_modules)
    if a.fusion is None:
        a.fusion = a.spec.qk_norm
        config['arguments']['fusion'] = a.fusion
    capture_batches = a.capture_batches or a.batches
    if not set(a.batches).issubset(capture_batches):
        p.error('--capture-batches must include every measured batch')
    maxb = max(capture_batches)
    options = dict(model=str(a.model), dtype='bfloat16', kv_cache_dtype='auto',
        tensor_parallel_size=1, distributed_executor_backend='uni', max_model_len=9216,
        max_num_seqs=maxb, max_num_batched_tokens=maxb * 9216,
        gpu_memory_utilization=a.memory_fraction, enable_prefix_caching=False,
        enable_chunked_prefill=False, async_scheduling=False, enforce_eager=False,
        mamba_ssm_cache_dtype='float32', gdn_prefill_backend=a.linear_prefill,
        compilation_config=dict(mode=3 if a.compile else 0,
            compile_sizes=capture_batches if a.compile else [],
            cudagraph_mode='FULL_DECODE_ONLY' if a.graph else 'NONE',
            cudagraph_capture_sizes=capture_batches if a.graph else [],
            max_cudagraph_capture_size=maxb if a.graph else 0,
            pass_config=dict(enable_qk_norm_rope_fusion=a.fusion)),
        seed=20261118, disable_log_stats=True)
    if a.spec.is_multimodal:
        options.update(language_model_only=True, limit_mm_per_prompt={'image': 0, 'video': 0})
    if hasattr(a, 'kv_cache_memory_bytes'):
        options['kv_cache_memory_bytes'] = a.kv_cache_memory_bytes
    if HARDWARE == 'h100' and maxb > 1:
        # Advance equal-length prompts in lockstep so the probe still sees a
        # simultaneous, fixed-position decode after bounded-memory prefill.
        options.update(max_num_batched_tokens=8192, enable_chunked_prefill=True,
                       long_prefill_token_threshold=8192 // maxb)
    if a.attention != 'auto':
        options['attention_config'] = dict(backend=a.attention)
    if a.flash_attn_version:
        options.setdefault('attention_config', {})['flash_attn_version'] = a.flash_attn_version
    if a.max_autotune:
        options['compilation_config']['inductor_compile_config'] = dict(
            max_autotune=True, max_autotune_gemm_backends='ATEN,TRITON',
            **{'triton.cudagraphs': False})
    templates = {}
    original = cudagraph_utils.set_forward_context
    def capture_context(*args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            frame = inspect.currentframe().f_back
            try:
                if 'model_inputs' in frame.f_locals:
                    templates[kwargs['num_tokens']] = dict(context_args=args,
                        context_kwargs=dict(kwargs), model_inputs=frame.f_locals['model_inputs'])
            finally:
                del frame
        return original(*args, **kwargs)
    cudagraph_utils.set_forward_context = capture_context
    try:
        llm = LLM(**options)
    finally:
        cudagraph_utils.set_forward_context = original
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    assert type(runner).__module__ == 'vllm.v1.worker.gpu.model_runner'
    assert runner.model_config.dtype == torch.bfloat16 and runner.kv_cache_dtype == torch.bfloat16
    if a.compile:
        assert cudagraph_utils.has_compiled_submodule(runner.model)
    if a.graph:
        assert all(b in templates for b in capture_batches), templates.keys()
    config.update(options=options, native_graphs=[str(x) for x in runner.cudagraph_manager.graphs],
                  actual_model=type(runner.model).__name__,
                  actual_attention_implementations=[dict(layer=name,
                      layer_type=type(layer).__name__,
                      implementation=type(getattr(layer, 'impl', None)).__name__,
                      gdn_prefill_backend=getattr(layer, 'gdn_prefill_backend', None),
                      packed_recurrent_decode=getattr(layer, 'enable_packed_recurrent_decode', None),
                      flash_attention_version=getattr(getattr(layer, 'impl', None), 'vllm_flash_attn_version', None))
                      for name, layer in runner.compilation_config.static_forward_context.items()],
                  actual_compilation_policy=dict(static_decode_max_autotune=a.compile and vllm_envs.VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE,
                      static_decode_coordinate_descent=a.compile and vllm_envs.VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING,
                      dynamic_range_max_autotune=a.compile and a.max_autotune),
                  actual_attention_groups=[dict(backend=g.backend.get_name(),
                    layer_count=len(g.layer_names), kv_spec=type(g.kv_cache_spec).__name__,
                    block_size=g.kv_cache_spec.block_size)
                    for groups in runner.attn_groups for g in groups])
    write(a.output / 'run.json', config)
    probe = Probe(runner, a, templates, llm.llm_engine.output_processor)
    try:
        with torch.inference_mode():
            for b in a.batches:
                for c in a.contexts:
                    fx = fixture(b, c)
                    probe.armed = (b, c, fx)
                    outputs = llm.generate([{'prompt_token_ids': ids} for ids in fx['prompts']],
                        [SamplingParams(temperature=0, max_tokens=2, min_tokens=2,
                            ignore_eos=True, detokenize=False, allowed_token_ids=[t]) for t in fx['tokens']],
                        use_tqdm=False)
                    assert probe.armed is None, 'No complete batch decode observed'
                    assert probe.measured_req_ids == [o.request_id for o in outputs], 'Request order differs from fixture'
                    for o, t in zip(outputs, fx['tokens']):
                        assert list(o.outputs[0].token_ids) == [t, t]
    finally:
        probe.close()
    finish(a, config, probe.rows)


if __name__ == '__main__':
    main()
