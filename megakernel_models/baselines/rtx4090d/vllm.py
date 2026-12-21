"""Measure MRv2's production decode forward and LM head at a fixed position."""
import inspect
import random
from unittest.mock import patch

from .common import parse_args, measure, finish


def main():
    a = parse_args('vllm')
    import torch
    from vllm import LLM, SamplingParams
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.gpu import cudagraph_utils, model_runner
    from vllm.v1.worker.gpu.cudagraph_utils import has_compiled_submodule

    torch.set_num_threads(8)
    captures = []

    def capture_context(*args, **kwargs):
        if kwargs.get('num_tokens') == 8 and torch.cuda.is_current_stream_capturing():
            inputs = inspect.currentframe().f_back.f_locals['model_inputs']
            captures.append((args, kwargs, inputs))
        return set_forward_context(*args, **kwargs)

    compile_config = dict(mode=3 if a.compile else 0, compile_sizes=[8],
                          cudagraph_mode='FULL_DECODE_ONLY' if a.graph else 'NONE',
                          cudagraph_capture_sizes=[8], max_cudagraph_capture_size=8)
    if a.spec.qk_norm:
        compile_config['pass_config'] = dict(enable_qk_norm_rope_fusion=True)
    with patch.object(cudagraph_utils, 'set_forward_context', capture_context):
        llm = LLM(model=str(a.model), dtype='bfloat16', kv_cache_dtype='auto',
                  tensor_parallel_size=1, pipeline_parallel_size=1, distributed_executor_backend='uni',
                  max_model_len=8256, max_num_seqs=8, max_num_batched_tokens=2048,
                  gpu_memory_utilization=a.gpu_memory_utilization, enable_prefix_caching=True, enable_chunked_prefill=True,
                  async_scheduling=False, enforce_eager=not (a.compile or a.graph),
                  compilation_config=compile_config, attention_config=dict(backend=a.backend),
                  seed=20261027, disable_log_stats=True)
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    assert runner.model_config.dtype == runner.kv_cache_dtype == torch.bfloat16
    assert int(runner.compilation_config.mode) == compile_config['mode']
    assert not a.compile or has_compiled_submodule(runner.model)
    assert not a.graph or captures
    rows = []
    live = {}
    native_sample = runner.sample
    armed = None

    def live_context(*args, **kwargs):
        frame = inspect.currentframe().f_back
        if frame.f_code.co_name == 'execute_model':
            batch = frame.f_locals['input_batch']
            if armed and not batch.has_prefill and batch.num_reqs == 8:
                assert not a.graph
                live['batch'] = batch
                live['template'] = (args, kwargs, frame.f_locals['model_inputs'])
        return set_forward_context(*args, **kwargs)

    def graph_hook(desc):
        frame = inspect.currentframe().f_back
        batch = frame.f_locals['input_batch']
        if armed and not batch.has_prefill and batch.num_reqs == 8:
            assert desc.num_tokens == desc.num_reqs == 8
            live['batch'] = batch
            live['template'] = captures[-1]
            for key in ('input_ids', 'positions'):
                assert captures[-1][2][key].data_ptr() == frame.f_locals['model_inputs'][key].data_ptr()
        return native_graph(desc)

    def sample(hidden, batch, grammar):
        nonlocal armed
        if armed and live.get('batch') is batch:
            c, rnd = armed
            armed = None
            fx = a.fixtures[str(c)]
            states = runner.req_states
            slots = [states.req_id_to_index[rid] for rid in batch.req_ids]
            prompts = states.all_token_ids.gpu[slots, :c].tolist()
            order = [fx['prompts'].index(p) for p in prompts]
            assert sorted(order) == list(range(8))
            assert batch.positions[:8].tolist() == [c]*8 and batch.seq_lens[:8].tolist() == [c+1]*8
            assert batch.input_ids[:8].tolist() == [fx['tokens'][i] for i in order]
            idx = batch.logits_indices.clone()
            expected = runner.model.compute_logits(hidden[idx]).clone()
            args, kwargs, inputs = live.pop('template')
            copy = torch.empty_like(hidden) if a.graph else None

            def full_forward():
                with set_forward_context(*args, **kwargs):
                    h = runner.model(**inputs)
                if copy is not None:
                    h = copy.copy_(h)
                return runner.model.compute_logits(h[idx])

            step = full_forward
            if a.graph:
                for _ in range(3):
                    logits = full_forward()
                assert torch.equal(expected, logits)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    logits = full_forward()

                def step():
                    graph.replay()
                    return logits

            measure(step, expected, a, rows, c, rnd, sorted(range(8), key=order.__getitem__))
        return native_sample(hidden, batch, grammar)

    from contextlib import ExitStack
    rng = random.Random(20261027)
    with torch.inference_mode(), ExitStack() as stack:
        if a.graph:
            native_graph = runner.cudagraph_manager.run_fullgraph
            stack.enter_context(patch.object(runner.cudagraph_manager, 'run_fullgraph', graph_hook))
        else:
            stack.enter_context(patch.object(model_runner, 'set_forward_context', live_context))
        stack.enter_context(patch.object(runner, 'sample', sample))
        for rnd in range(a.rounds):
            for c in rng.sample(a.contexts, len(a.contexts)):
                fx = a.fixtures[str(c)]
                reqs = [{'prompt_token_ids': p} for p in fx['prompts']]
                llm.generate(reqs, SamplingParams(temperature=0, max_tokens=1, detokenize=False),
                             use_tqdm=False)
                params = [SamplingParams(temperature=0, max_tokens=2, min_tokens=2, ignore_eos=True,
                                         detokenize=False, allowed_token_ids=[t]) for t in fx['tokens']]
                live.clear()
                armed = (c, rnd)
                outputs = llm.generate(reqs, params, use_tqdm=False)
                assert armed is None, 'did not measure a full aligned decode'
                for result, token in zip(outputs, fx['tokens'], strict=True):
                    assert list(result.outputs[0].token_ids) == [token, token]
    backends = sorted({g.backend.__name__ for groups in runner.attn_groups for g in groups})
    finish('vllm', a, rows, backends)


if __name__ == '__main__':
    main()
