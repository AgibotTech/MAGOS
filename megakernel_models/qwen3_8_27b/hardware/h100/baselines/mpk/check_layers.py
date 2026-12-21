"""Check checkpoint layers 0 and 3 against the same two layers in HF."""
from agent.paths import local_runtime
from megakernel_models.config import resolve_checkpoint

local_runtime()

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
from megakernel_models.baselines.h100 import common
from .benchmark import prefill
from .decode import Decode


@torch.inference_mode()
def check(batch, context, output, model='qwen3_8_27b'):
    torch.set_num_threads(4)
    path = resolve_checkpoint(model)
    raw_cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg = getattr(raw_cfg, 'text_config', raw_cfg)
    cfg.layer_types = ['linear_attention', 'full_attention']
    cfg.num_hidden_layers = 2
    cfg._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3_5ForCausalLM(cfg).eval()

    fx = common.fixture(batch, context)
    prompts = torch.tensor(fx['prompts'])
    tokens = torch.tensor(fx['tokens'])
    # Load only the embedding rows accessed by these fixtures; retain the whole LM head.
    subset, inverse = torch.cat([prompts.flatten(), tokens]).unique(return_inverse=True)
    prompts = inverse[:prompts.numel()].reshape_as(prompts)
    tokens = inverse[-batch:]
    model.model.embed_tokens = torch.nn.Embedding(len(subset), cfg.hidden_size)
    index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for key in model.state_dict():
        source = key.replace('model.', 'model.language_model.', 1).replace('.layers.1.', '.layers.3.')
        with safe_open(path / index[source], framework='pt') as shard:
            w = shard.get_tensor(source)
            weights[key] = w.index_select(0, subset) if key == 'model.embed_tokens.weight' else w
    model.load_state_dict(weights, assign=True)
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg, device='cpu')
    model.cuda()
    cache = model.model(prompts.cuda(), use_cache=True).past_key_values
    expected = model(tokens.cuda()[:, None], past_key_values=cache).logits[:, 0].cpu().float()
    del cache
    histories = prefill(model, prompts.tolist())
    model.cpu()
    torch.cuda.empty_cache()

    engine = Decode(model, batch, max(common.CONTEXTS), worker_config=(64, 8))
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    engine.pk.compile(output_dir=str(output))
    try:
        engine.set_context(context, tokens, histories)
        engine.pk()
        torch.cuda.synchronize()
        first = engine.logits.cpu()
        engine.set_context(context, tokens, histories)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        begin.record(stream)
        end.record(stream)
        engine.pk.launch_func(stream.cuda_stream, begin.cuda_event, end.cuda_event)
        end.synchronize()
        assert begin.elapsed_time(end) > 0
        result = dict(batch=batch, context=context, layers=[0, 3], requests=batch,
                      vocab=cfg.vocab_size, workers=64, schedulers=8,
                      replay_exact=torch.equal(engine.logits.cpu(), first),
                      numerics=common.numerical_stats(first, expected))
        common.write(output / 'check.json', result)
        stats = result['numerics']
        if not (result['replay_exact'] and stats['finite'] and stats['top1_match']
                and stats['cosine'] >= .999):
            raise RuntimeError(f'Layer check failed; see {output / "check.json"}')
    finally:
        engine.pk.finalize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, required=True, choices=common.BATCHES)
    parser.add_argument('--context', type=int, default=16, choices=common.CONTEXTS)
    parser.add_argument('--model', default='qwen3_8_27b', help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.batch, args.context, args.output.resolve(), args.model)
