"""Numerical comparison and fixed-state decode accounting for model benchmarks."""
import math


def reference_logits(directory):
    """Read fixed HF logits, normalizing integer and JSON-style context keys."""
    import gzip
    from pathlib import Path

    path = Path(directory) / "hf_reference.pt.gz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing HF reference logits at {path}. "
            "Capture them with `magos reference <asset>` before running benchmarks."
        )
    import torch

    with gzip.open(path, "rb") as stream:
        rows = torch.load(stream, map_location="cpu", weights_only=True)
    return {int(length): logits for length, logits in rows.items()}


def relative_score(cases):
    """Geometric mean candidate/baseline latency; lower is better."""
    ratios = [c['candidate_gpu_decode_us'] / c['baseline_gpu_decode_us'] for c in cases]
    if not ratios or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise ValueError('latencies must be finite and positive')
    return math.exp(sum(math.log(x) for x in ratios) / len(ratios))


def useful_bytes(accounting, context, batch=1):
    """Weights are shared across batch; historical KV/gathers scale with requests."""
    return (int(accounting["weight_bytes"]) + batch *
            (int(accounting["kv_bytes_per_token"]) * context + int(accounting["embedding_bytes_per_request"])))


def mbu(accounting, context, elapsed_us, bandwidth_gbps, batch=1):
    """Useful bandwidth / nominal bandwidth (fraction, consistent with results)."""
    return useful_bytes(accounting, context, batch) / (elapsed_us * bandwidth_gbps * 1000)


def logits_stats(actual, reference, *, relative=False):
    import torch
    if actual.shape != reference.shape:
        raise ValueError(f"Logit shapes differ: {actual.shape} and {reference.shape}")
    x, y = actual.float().flatten().double(), reference.float().flatten().double()
    finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
    error = (x - y).abs()
    result = dict(cosine=float(torch.nn.functional.cosine_similarity(x, y, dim=0)) if finite else None,
                  max_abs=float(error.max()) if finite else None,
                  rmse=float(error.square().mean().sqrt()) if finite else None,
                  finite=finite, top1_match=finite and int(x.argmax()) == int(y.argmax()))
    if relative:
        result["max_rel"] = float((error / y.abs().clamp_min(1e-6)).max()) if finite else None
    return result


def batch_stats(actual, reference, *, relative=False):
    """Report each request and the worst value of each metric across requests."""
    if actual.shape != reference.shape or actual.ndim != 2 or not len(actual):
        raise ValueError(f"Expected matching [batch, vocabulary] logits, got {actual.shape} and {reference.shape}")
    rows = [logits_stats(x, y, relative=relative) for x, y in zip(actual, reference)]
    return dict(aggregate_stats(rows), requests=rows)


def aggregate_stats(rows):
    """Worst errors and agreement across requests or independent runs."""
    finite = all(row["finite"] for row in rows)
    result = dict(finite=finite, top1_match=all(row["top1_match"] for row in rows))
    for name in ("cosine", "max_abs", "rmse", "max_rel"):
        if name in rows[0]:
            reduce = min if name == "cosine" else max
            result[name] = reduce(row[name] for row in rows) if finite else None
    return result


def numerical_stats(actual, reference):
    """Engine baselines record relative error and flatten a single request."""
    measure = logits_stats if actual.ndim < 2 or len(actual) == 1 else batch_stats
    return measure(actual, reference, relative=True)
