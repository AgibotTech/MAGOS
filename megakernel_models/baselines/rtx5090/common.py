"""Shared Blackwell measurement helpers; defers GPU imports until runtime."""
from __future__ import annotations

import json

from agent.paths import baseline_runtime
from megakernel_models import Asset
from megakernel_models.baselines import rtx_results
from megakernel_models.config import resolve_checkpoint
from megakernel_models.spec import ModelSpec

CONTEXTS = (16, 128, 1024, 8192)


def prepare_output(args):
    baseline_runtime()
    args.model = resolve_checkpoint(args.model)
    args.spec = ModelSpec.from_checkpoint(args.model)
    args.input_tokens = args.input_tokens.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)


def batch_inputs(fixtures, context, batch):
    case = fixtures[str(context)]
    prompts, tokens = case['prompts'], case['tokens']
    if len(prompts) != batch or len(tokens) != batch or any(len(p) != context for p in prompts):
        raise ValueError(f'Fixture shape differs from batch={batch}, context={context}')
    if len(set(map(tuple, prompts))) != batch:
        raise ValueError('Expected distinct prompts for all requests')
    return prompts, tokens


def summarize_output(args, configuration, rows):
    asset = Asset(args.input_tokens.parent.parent)
    if asset.batch != args.batch:
        raise ValueError(f"Expected batch {asset.batch}, got {args.batch}")
    results = rtx_results(asset, args.out, rows, args.contexts, args.rounds)
    report = dict(model=asset.model, hardware=asset.hardware, batch=asset.batch,
                  engine=configuration["engine"], configuration=configuration, results=results)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
