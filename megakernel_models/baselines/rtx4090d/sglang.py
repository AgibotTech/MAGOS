"""SGLang decode on the native batch-8 KV pages and attention metadata."""
import random
from .common import parse_args, measure, finish


def main():
    a = parse_args('sglang')
    import torch
    import sglang.benchmark.one_batch as bench
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.server_args import ServerArgs, PortArgs
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config

    if a.compile and not a.graph:
        raise ValueError('This SGLang decode compiler runs during graph capture')
    torch.set_num_threads(8)
    args = ServerArgs(model_path=str(a.model), dtype='bfloat16', kv_cache_dtype='bf16',
                      tp_size=1, max_running_requests=8, max_total_tokens=8*8256, context_length=8256,
                      mem_fraction_static=a.mem_fraction_static, attention_backend=a.backend,
                      enable_torch_compile=a.compile, torch_compile_max_bs=8,
                      cuda_graph_backend_decode='full' if a.graph else None,
                      disable_decode_cuda_graph=not a.graph, cuda_graph_bs_decode=[8],
                      cuda_graph_max_bs_decode=8, disable_prefill_cuda_graph=True, disable_radix_cache=True,
                      disable_overlap_schedule=True, random_seed=20261027,
                      enable_fused_qk_norm_rope=a.spec.qk_norm)
    _set_envs_and_config(args)
    initialize_moe_config(args)
    initialize_fp8_gemm_config(args)
    initialize_fp4_gemm_config(args)
    wrapped, _ = bench.load_model(args, PortArgs.init_new(args), 0, 0)
    runner = wrapped.torch_runner
    gr = runner.decode_cuda_graph_runner
    if a.graph:
        assert type(gr.backend).__name__ == 'FullCudaGraphBackend'
        assert gr.enable_torch_compile == a.compile
        assert not a.compile or 8 in gr.compile_bs
    assert runner.kv_cache_dtype == runner.model_config.dtype == torch.bfloat16
    rows = []
    rng = random.Random(20261027)
    with torch.inference_mode():
        for rnd in range(a.rounds):
            for c in rng.sample(a.contexts, len(a.contexts)):
                fx = a.fixtures[str(c)]
                wrapped.clear()
                reqs = bench.prepare_synthetic_inputs_for_latency_test(8, c, fx['prompts'])
                _, _, batch = wrapped.extend(reqs[:1])
                for req in reqs[1:]:
                    _, _, other = wrapped.extend([req])
                    batch.merge_batch(other)
                batch.input_ids = torch.tensor(fx['tokens'], dtype=torch.int64, device='cuda')
                batch.prepare_for_decode()
                bench._maybe_prepare_mlp_sync_batch(batch, runner)
                fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
                result = runner.forward(fb)
                assert result.can_run_graph == a.graph
                assert fb.positions.tolist() == [c]*8 and fb.seq_lens.tolist() == [c+1]*8
                assert fb.input_ids.tolist() == fx['tokens']
                if a.graph:
                    key = gr._replay_graph_key
                    graph = gr.backend._graphs[key]
                    output = gr.backend._outputs[key]

                    def step():
                        graph.replay()
                        return output.next_token_logits
                else:
                    def step():
                        return runner.model.forward(fb.input_ids, fb.positions, fb).next_token_logits

                with forward_context(ForwardContext(runner.attn_backend)):
                    measure(step, result.logits_output.next_token_logits.clone(), a, rows, c, rnd)
    finish('sglang', a, rows, type(runner.attn_backend).__name__)


if __name__ == '__main__':
    main()
