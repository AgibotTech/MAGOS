"""vLLM MRv2 compiled batch decode through the native LM head at a fixed position."""
import argparse
import dataclasses
import importlib.metadata
import inspect
import json
import os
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



def telemetry():
    fields = 'driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used'
    result = subprocess.run(['nvidia-smi', '--query-gpu=' + fields,
                             '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return dict(fields=fields.split(','), rows=result.stdout.strip().splitlines(),
                returncode=result.returncode, unix_ns=time.time_ns())


def timed_events(torch, fn, reps):
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for begin, end in zip(starts, ends):
        begin.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [begin.elapsed_time(end) * 1000 for begin, end in zip(starts, ends)]


class FixedDecodeProbe:
    """Python hooks only around setup/sample boundaries; no timed model edits."""

    def __init__(self, runner, out, reps, rng, native_capture_template, batch=1):
        from vllm.config.compilation import CUDAGraphMode
        self.runner, self.out, self.reps, self.rng = runner, out, reps, rng
        self.batch = batch
        self.full_mode = CUDAGraphMode.FULL
        self.manager = runner.cudagraph_manager
        self.native_run = self.manager.run_fullgraph
        self.native_sample = runner.sample
        self.last_desc = None
        self.last_forward = None
        self.armed = None
        self.rows = []
        self.native_capture_template = native_capture_template
        self.manager.run_fullgraph = self.record_fullgraph
        runner.sample = self.sample_hook

    def restore_hooks(self):
        self.manager.run_fullgraph = self.native_run
        self.runner.sample = self.native_sample

    def record_fullgraph(self, desc):
        self.last_desc = desc
        # Capture prepared native forward operands at the execute_model boundary.
        frame = inspect.currentframe().f_back
        try:
            assert frame.f_code.co_name == 'execute_model'
            self.last_forward = {name: frame.f_locals[name] for name in (
                'model_inputs', 'attn_metadata', 'slot_mappings_by_layer',
                'input_batch', 'dp_sync_state')}
        finally:
            del frame
        return self.native_run(desc)

    def sample_hook(self, hidden_states, input_batch, grammar_output):
        # Measure only aligned one-token decode steps; leave prefill untouched.
        if self.armed is not None and not input_batch.has_prefill:
            if input_batch.num_reqs != self.batch:
                return self.native_sample(hidden_states, input_batch, grammar_output)
            assert input_batch.num_tokens == self.batch
            self.measure(hidden_states, input_batch)
        return self.native_sample(hidden_states, input_batch, grammar_output)

    def measure(self, hidden_states, batch):
        import torch
        from vllm.forward_context import set_forward_context
        spec = self.armed
        self.armed = None
        pos = spec['context']
        n = self.batch
        actual_positions = batch.positions[:n].cpu().tolist()
        actual_lengths = batch.seq_lens[:n].cpu().tolist()
        actual_input = batch.input_ids[:n].cpu().tolist()
        assert actual_positions == [pos] * n, actual_positions
        assert actual_lengths == [pos + 1] * n, actual_lengths
        token_history = self.runner.req_states.all_token_ids.gpu
        request_rows = token_history[batch.idx_mapping[:n].long(), :pos].cpu().tolist()
        output_order = [request_rows.index(prompt) for prompt in spec['prompt_ids']]
        assert [actual_input[i] for i in output_order] == spec['decode_input_token'], actual_input
        assert batch.logits_indices.cpu().tolist() == list(range(n))
        desc = self.last_desc
        assert desc is not None and desc.cg_mode == self.full_mode
        assert desc.num_tokens == desc.num_reqs == n, desc
        assert desc.num_ubatches == 1
        forward = self.last_forward
        assert forward is not None and forward['input_batch'] is batch
        assert forward['attn_metadata'] is not None
        assert forward['slot_mappings_by_layer'] is not None
        template = self.native_capture_template
        for name in ('input_ids', 'positions'):
            assert template['model_inputs'][name].data_ptr() == forward['model_inputs'][name].data_ptr()
        native_graph = self.manager.graphs[desc]
        persistent_hidden = self.manager.hidden_states[:n]
        assert hidden_states.data_ptr() == persistent_hidden.data_ptr()
        indices = batch.logits_indices.clone()
        before = self.runner.model.compute_logits(hidden_states[indices]).clone()
        assert list(before.shape) == [n, self.runner.vocab_size]
        assert torch.isfinite(before).all().item()

        def native_sequence():
            native_graph.replay()
            # These are exactly the two expressions in MRv2 sample(), before
            # grammar masks / sampling / request-state updates.
            sample_hidden = persistent_hidden[indices]
            return self.runner.model.compute_logits(sample_hidden)

        for _ in range(10):
            native_sequence()
        torch.cuda.synchronize()
        # Recapture the compiled model invocation plus hidden-state copy and LM head
        # using the original native capture context and updated persistent buffers.
        captured_hidden = torch.empty_like(persistent_hidden)

        def compiled_full_sequence():
            with set_forward_context(*template['context_args'], **template['context_kwargs']):
                model_output = self.runner.model(**template['model_inputs'])
            captured_hidden.copy_(model_output)
            return self.runner.model.compute_logits(captured_hidden[indices])

        for _ in range(3):
            recaptured_reference = compiled_full_sequence()
        torch.cuda.synchronize()
        assert torch.equal(before, recaptured_reference), 'Recaptured native forward differs from native FULL graph'
        outer = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(outer, stream=capture_stream):
            logits = compiled_full_sequence()
        torch.cuda.current_stream().wait_stream(capture_stream)
        outer.replay()
        torch.cuda.synchronize()
        assert torch.equal(before, logits), 'Outer wrapper differs from native full-logit path'

        for _ in range(10):
            outer.replay()
        torch.cuda.synchronize()
        before_telemetry = telemetry()
        measurement_order = ['outer_full_logits', 'native_model_graph_plus_eager_head']
        self.rng.shuffle(measurement_order)
        measurements = {}
        for label in measurement_order:
            fn = outer.replay if label == 'outer_full_logits' else native_sequence
            measurements[label] = timed_events(torch, fn, self.reps)

        slope_order = [16, 80]
        self.rng.shuffle(slope_order)
        slope_totals = {}
        for count in slope_order:
            torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(count):
                outer.replay()
            torch.cuda.synchronize()
            slope_totals[count] = (time.perf_counter() - started) * 1e6
        outer.replay()
        torch.cuda.synchronize()
        exact = torch.equal(before, logits)
        assert exact, 'Fixed-position replay changed full logits'
        assert torch.isfinite(logits).all().item()
        assert batch.positions[:n].cpu().tolist() == [pos] * n
        assert batch.seq_lens[:n].cpu().tolist() == [pos + 1] * n
        assert batch.input_ids[:n].cpu().tolist() == actual_input
        if spec['round'] == 0:
            torch.save(logits.detach().cpu()[output_order], self.out / f'logits_context{pos}.pt')
        samples = measurements['outer_full_logits']
        native_samples = measurements['native_model_graph_plus_eager_head']
        row = dict(**spec, samples_us=samples, median_us=statistics.median(samples),
                   min_us=min(samples), max_us=max(samples),
                   measurement_order=measurement_order,
                   native_sequence_samples_us=native_samples,
                   native_sequence_median_us=statistics.median(native_samples),
                   wrapper_scope='recaptured unchanged native compiled forward using original native capture context/current production buffers + native persistent hidden copy + native gather + unchanged compute_logits',
                   native_sequence_scope='same native FULL graph + eager native gather/compute_logits, CUDA events include launch gaps',
                   native_full_graph_includes_lm_head=False,
                   uses_original_graph_as_child=False,
                   recaptures_native_compiled_forward=True,
                   outer_graph_includes_full_logits=True,
                   slope_replay_order=slope_order, slope_total_us=slope_totals,
                   slope_us=(slope_totals[80] - slope_totals[16]) / 64,
                   positions=actual_positions, seq_lens=actual_lengths,
                   graph_descriptor=dataclasses.asdict(desc),
                   hidden_shape=list(hidden_states.shape), logits_shape=list(logits.shape),
                   next_token=[int(x) for x in logits.argmax(dim=-1).tolist()],
                   batch=n, request_order=actual_input,
                   replay_logits_exact=exact, native_vs_outer_logits_exact=True, finite=True,
                   can_run_native_full_graph=True,
                   telemetry_before=before_telemetry, telemetry_after=telemetry())
        self.rows.append(row)
        with (self.out / 'raw_samples.jsonl').open('a') as stream:
            stream.write(json.dumps(row, default=str) + '\n')
        save(self.out / 'progress.json', dict(completed=len(self.rows), last=row))
        print('VLLM_FIXED_DECODE', spec['round'], pos, round(row['median_us'], 3),
              'us; native sequence', round(row['native_sequence_median_us'], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--input-tokens', type=Path, required=True)
    parser.add_argument('--output', '--out', dest='out', type=Path, required=True)
    parser.add_argument('--contexts', type=int, nargs='+', default=list(CONTEXTS))
    parser.add_argument('--attention-backend', default='FLASHINFER')
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--compile-mode', type=int, default=3,
                        help='vLLM compilation mode; 3 is full inductor compilation')
    parser.add_argument('--gpu-memory-utilization', type=float, default=.35)
    parser.add_argument('--max-model-len', type=int, default=9216)
    parser.add_argument('--prefill-token-budget', type=int,
                        help='Chunk prefills and prime prefixes before batching decode')
    parser.add_argument('--kv-cache-bytes', type=int, help='Explicit native KV pool size in bytes')
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--reps', type=int, default=31)
    parser.add_argument('--qk-norm-rope-fusion', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable QK-norm+RoPE fusion (defaults to ModelSpec.qk_norm)')
    a = parser.parse_args()
    prepare_output(a)
    if a.qk_norm_rope_fusion is None:
        a.qk_norm_rope_fusion = a.spec.qk_norm
    os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    os.environ.setdefault('VLLM_CACHE_ROOT', str(a.out.parent / 'vllm_cache'))
    os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR', str(a.out.parent / 'inductor_cache'))
    import torch
    from vllm import LLM, SamplingParams
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule
    from vllm.v1.worker.gpu import cudagraph_utils
    torch.set_num_threads(8)
    torch.manual_seed(20261027)
    version = importlib.metadata.version('vllm')
    if version.split('+', 1)[0] != '0.32.0':
        warnings.warn(f'Expected pinned vllm 0.32.0, found {version}; proceeding anyway', RuntimeWarning, stacklevel=1)
    options = dict(model=str(a.model), dtype='bfloat16', kv_cache_dtype='auto',
                   tensor_parallel_size=1, pipeline_parallel_size=1,
                   distributed_executor_backend='uni', max_model_len=a.max_model_len,
                   max_num_seqs=a.batch, max_num_batched_tokens=a.prefill_token_budget or a.batch * a.max_model_len,
                   gpu_memory_utilization=a.gpu_memory_utilization,
                   enable_prefix_caching=bool(a.prefill_token_budget), enable_chunked_prefill=bool(a.prefill_token_budget),
                   kv_cache_memory_bytes=a.kv_cache_bytes,
                   async_scheduling=False, enforce_eager=False,
                   compilation_config=dict(mode=a.compile_mode, compile_sizes=[a.batch], cudagraph_mode='FULL_DECODE_ONLY',
                                           cudagraph_capture_sizes=[a.batch], max_cudagraph_capture_size=a.batch),
                   seed=20261027, disable_log_stats=True)
    if a.attention_backend != 'auto':
        options['attention_config'] = dict(backend=a.attention_backend)
    if a.qk_norm_rope_fusion:
        options['compilation_config']['pass_config'] = dict(enable_qk_norm_rope_fusion=True)
    capture_templates = []
    original_capture_context = cudagraph_utils.set_forward_context

    def record_capture_context(*args, **kwargs):
        if kwargs.get('num_tokens') == a.batch and torch.cuda.is_current_stream_capturing():
            frame = inspect.currentframe().f_back
            try:
                assert 'model_inputs' in frame.f_locals
                capture_templates.append(dict(context_args=args, context_kwargs=dict(kwargs),
                                               model_inputs=frame.f_locals['model_inputs']))
            finally:
                del frame
        return original_capture_context(*args, **kwargs)

    cudagraph_utils.set_forward_context = record_capture_context
    try:
        llm = LLM(**options)
    finally:
        cudagraph_utils.set_forward_context = original_capture_context
    assert capture_templates, 'Missing original native FULL capture context'
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    assert type(runner).__module__ == 'vllm.v1.worker.gpu.model_runner', type(runner)
    if a.spec.architectures:
        assert type(runner.model).__name__ in a.spec.architectures, (type(runner.model).__name__, a.spec.architectures)
    text_cfg = getattr(runner.model_config.hf_config, 'text_config', runner.model_config.hf_config)
    assert text_cfg.num_hidden_layers == a.spec.layers
    assert runner.model_config.dtype == torch.bfloat16
    assert runner.kv_cache_dtype == torch.bfloat16
    assert runner.model.lm_head.weight.dtype == torch.bfloat16
    assert runner.model_config.quantization is None
    assert has_compiled_submodule(runner.model), 'Expected vLLM native compilation'
    assert runner.cudagraph_manager is not None and runner.cudagraph_manager.graphs
    input_tokens = json.loads(a.input_tokens.read_text())
    run_config = dict(engine='vllm', version=version, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), model=repo_relative(a.model), dtype='bfloat16', batch_size=a.batch,
        contexts=a.contexts, attention_backend=a.attention_backend, compile_sizes=[a.batch],
        compile_mode=a.compile_mode, full_cuda_graph=True, max_model_len=a.max_model_len,
        prefill_token_budget=a.prefill_token_budget, kv_cache_bytes=a.kv_cache_bytes,
        gpu_memory_utilization=a.gpu_memory_utilization,
        qk_norm_rope_fusion=a.qk_norm_rope_fusion,
        scope='fixed_position_gpu_decode_to_full_logits; recapture native compiled model plus native LM head',
        excludes=['prefill', 'sampling', 'CPU scheduler'])
    save(a.out / 'run.json', run_config)
    rng = random.Random(20261027)
    probe = FixedDecodeProbe(runner, a.out, a.reps, rng, capture_templates[-1], batch=a.batch)
    try:
        with torch.inference_mode():
            for rnd in range(a.rounds):
                order = list(a.contexts)
                rng.shuffle(order)
                for pos in order:
                    prompts, tokens = batch_inputs(input_tokens, pos, a.batch)
                    probe.last_desc = None
                    probe.last_forward = None
                    # Force the first sampled token outside timing so decode inputs match the fixture.
                    requests = [{'prompt_token_ids': p} for p in prompts]
                    sampling = [SamplingParams(temperature=0, max_tokens=2, min_tokens=2,
                                               ignore_eos=True, detokenize=False,
                                               allowed_token_ids=[t]) for t in tokens]
                    if a.prefill_token_budget:
                        # Prime prefixes separately when chunked prefill would split decode batches.
                        llm.reset_prefix_cache()
                        if pos * a.batch > a.prefill_token_budget:
                            llm.generate(requests, SamplingParams(max_tokens=1, detokenize=False),
                                         use_tqdm=False)
                    probe.armed = dict(round=rnd, context=pos, context_order=order,
                                       decode_input_token=tokens, prompt_ids=prompts)
                    outputs = llm.generate(requests, sampling, use_tqdm=False)
                    for out, t in zip(outputs, tokens):
                        assert list(out.outputs[0].token_ids) == [t, t]
                    assert probe.armed is None, 'No native FULL decode of the full batch was measured'
    finally:
        probe.restore_hooks()
    rows = probe.rows
    assert len(rows) == a.rounds * len(a.contexts)
    summarize_output(a, run_config, rows)


if __name__ == '__main__':
    main()
