"""Shared benchmark inputs, report paths and RTX comparison metrics."""
from pathlib import Path

from agent.paths import ROOT


def repo_relative(path):
    path = Path(path).absolute()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else "<external>"


def prompt_ids(tokenizer, length, request=0):
    text = ("A computer processes information using its processor and memory. "
            "Explain how these components work together in simple language. ")
    start = 3 * request
    ids = tokenizer.encode(text * ((length + start) // 10 + 4), add_special_tokens=False)
    return ids[start:start + length]


def rtx_results(asset, output, rows, contexts, rounds):
    """Compare engine logits with the fixed HF reference for each measured context."""
    from statistics import median
    import torch
    from megakernel_models.metrics import reference_logits, numerical_stats, mbu, useful_bytes

    ac = asset.config["accounting"]
    references = reference_logits(asset.path / "baselines")
    results = []
    for context in contexts:
        rr = [r for r in rows if r["context"] == context]
        if len(rr) != rounds:
            raise ValueError(f"Expected {rounds} rounds at context {context}, got {len(rr)}")
        times = [r["median_us"] for r in rr]
        us = median(times)
        actual = torch.load(output / f"logits_context{context}.pt", map_location="cpu", weights_only=True)
        stats = numerical_stats(actual, references[context])
        point = dict(context=context, gpu_decode_us=us, round_medians_us=times,
                     samples_us=[r["samples_us"] for r in rr],
                     replay_exact=all(r["replay_logits_exact"] for r in rr),
                     logical_bytes=useful_bytes(ac, context, asset.batch),
                     mbu=mbu(ac, context, us, ac["bandwidth_gbps"], asset.batch),
                     top1_matches=sum(r["top1_match"] for r in stats.get("requests", [stats])),
                     numerics=stats, numerical_pass=stats["finite"] and stats["cosine"] >= .999 and stats["top1_match"])
        if "slope_us" in rr[0]:
            slopes = [r["slope_us"] for r in rr]
            point.update(slope_us=slopes, slope_median_us=median(slopes), slope_min_us=min(slopes))
        if "native_sequence_median_us" in rr[0]:
            native = [r["native_sequence_median_us"] for r in rr]
            point.update(native_sequence_round_medians_us=native, native_sequence_median_us=median(native))
        results.append(point)
    return results
