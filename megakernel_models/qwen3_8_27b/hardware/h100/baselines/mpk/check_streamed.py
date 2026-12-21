"""Check all 64 layers against the published logits with four layers resident at a time."""
from agent.paths import local_runtime

local_runtime()

import argparse
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from megakernel_models.engine import load_model
from megakernel_models.qwen3_8_27b.config import check_text_only
from megakernel_models.baselines.h100 import common
from .benchmark import prefill
from .decode import Decode


class FourLayers(Decode):
    def activation(self, width, name):
        if name == 'layer_3_down':
            # Expose the residual before the final norm for the next group.
            self.residual = torch.empty((self.batch, width), dtype=torch.bfloat16, device='cuda')
            return self.attach(self.residual, name)
        return super().activation(width, name)


def prefill_in_layers(model, prompts):
    core = model.model
    core.embed_tokens.cuda()
    core.rotary_emb.cuda()
    core.norm.cuda()

    def load_layer(layer, args):
        layer.cuda()

    def release_layer(layer, args, output):
        layer.cpu()

    hooks = []
    for layer in core.layers:
        hooks.append(layer.register_forward_pre_hook(load_layer))
        hooks.append(layer.register_forward_hook(release_layer))
    try:
        return prefill(model, prompts)
    finally:
        for hook in hooks:
            hook.remove()
        core.cpu()


@torch.inference_mode()
def check(batch, context, output):
    torch.set_num_threads(8)
    fx = common.fixture(batch, context)
    model, _ = load_model('qwen3_8_27b', device='cpu', validate=check_text_only)
    histories = prefill_in_layers(model, fx['prompts'])
    hidden = model.model.embed_tokens(torch.tensor(fx['tokens']))
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    order = ['linear_attention'] * 3 + ['full_attention']
    layers = model.model.layers
    for start in range(0, len(layers), 4):
        group = layers[start:start + 4]
        assert [layer.block_type for layer in group] == order
        # Row i supplies request i's input residual to the graph's embedding task.
        core = SimpleNamespace(layers=group, norm=model.model.norm,
                               embed_tokens=SimpleNamespace(weight=hidden))
        part = SimpleNamespace(config=model.config, model=core, lm_head=model.lm_head)
        engine = FourLayers(part, batch, max(common.CONTEXTS), worker_config=(64, 8))
        if start == 0:
            engine.pk.compile(output_dir=str(output))
        else:
            engine.pk.load_mpk_kernel(str(output))
        try:
            states = [row[start:start + 4] for row in histories]
            engine.set_context(context, range(batch), states)
            engine.pk()
            torch.cuda.synchronize()
            hidden = engine.residual.cpu()
            if start + 4 == len(layers):
                logits = engine.logits.cpu()
        finally:
            engine.pk.finalize()
        del engine
        # MPK retains bound handlers on itself. Collect that cycle before
        # allocating the next group's projection weights.
        gc.collect()
        torch.cuda.empty_cache()
        print(f'Checked layers {start} through {start + 3}', flush=True)
    stats = common.numerical_stats(logits, fx['reference'])
    passed = stats['finite'] and stats['cosine'] >= .999 and stats['top1_match']
    common.write(output / 'check.json', dict(batch=batch, context=context, layers=len(layers),
                 layers_per_launch=4, workers=64, schedulers=8, vocab=logits.shape[-1],
                 reference=fx['source'], numerics=stats, numerical_pass=passed))
    if not passed:
        raise RuntimeError(f'Full-depth numerical check failed; see {output / "check.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, required=True, choices=common.BATCHES)
    parser.add_argument('--context', type=int, required=True, choices=common.CONTEXTS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.batch, args.context, args.output.resolve())
