"""Explicit per-request engine-relative cosine acceptance; no hidden threshold.

The original HF 0.999 gate remains a reported column. Engine measurements use
their own prefill, while MK uses HF prefill. This is an output-quality envelope
for those pipelines, not a matched-initial-state decode-error comparison.
"""
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def _policy(path):
    return json.loads(Path(path).read_text())


def assess(numerics, *, batch, context, policy=None):
    rows = [numerics] if isinstance(numerics, dict) else numerics
    assert len(rows) == batch
    strict = all(n['finite'] and n['cosine'] >= .999 and n['top1_match'] for n in rows)
    if policy is None:
        return dict(passed=strict, criterion='HF cosine >= 0.999 and matching top-1',
                    hf_cosine_0999_pass=strict, requests=[])
    spec = _policy(str(Path(policy).resolve()))
    thresholds = spec['cases'][str(batch)][str(context)]
    assert len(thresholds) == batch
    checks = []
    for index, (n, bound) in enumerate(zip(rows, thresholds)):
        finite = bool(n['finite'])
        cosine_pass = finite and n['cosine'] + spec['cosine_epsilon'] >= bound['cosine_min']
        top1_pass = bool(n['top1_match']) or not bound['top1_required']
        checks.append(dict(request=index, passed=cosine_pass and top1_pass,
            finite=finite, cosine_pass=cosine_pass, top1_pass=top1_pass,
            cosine_min=bound['cosine_min'],
            rmse_no_worse=finite and n['rmse'] <= bound['best_rmse'] + 1e-12,
            max_abs_no_worse=finite and n['max_abs'] <= bound['best_max_abs'] + 1e-12,
            baseline_sources=bound['sources']))
    return dict(passed=all(c['passed'] for c in checks),
        criterion=spec['criterion'], policy=str(policy), hf_cosine_0999_pass=strict,
        scope=spec['scope'], requests=checks)
