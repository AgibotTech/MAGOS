"""Capture independent Hugging Face logits for a published fixed-input asset."""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

from agent.paths import local_runtime

from .config import Asset, model_dimensions, resolve_checkpoint
from .engine import load_safetensors, prefill, reference_step


def _publish(path, payload, *, force):
    """Publish only a complete gzip stream, even if another writer finishes first."""
    import torch

    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staging = Path(directory) / path.name
        with gzip.open(staging, "wb", compresslevel=3) as stream:
            torch.save(payload, stream)
        if force:
            staging.replace(path)
        else:
            os.link(staging, path)


def generate_reference(asset, *, model=None, force=False) -> Path:
    """Generate [batch, vocabulary] CPU tensors independently of the optimized backend."""
    target = Asset.resolve(asset)
    directory = target.path / "baselines"
    output = directory / "hf_reference.pt.gz"
    if not force and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"{output} already exists. Use --force to replace it.")
    inputs = directory / "inputs.json"
    digest = hashlib.sha256(inputs.read_bytes()).hexdigest()
    if not target.contexts or len(set(target.contexts)) != len(target.contexts):
        raise ValueError("expected distinct, nonempty asset contexts")
    dims = model_dimensions(target.model)
    cases = {ctx: target.inputs(ctx) for ctx in target.contexts}
    for ctx, case in cases.items():
        for row in [*case["prompts"], case["tokens"]]:
            if any(type(t) is not int or not 0 <= t < dims.vocab for t in row):
                raise ValueError(f"{inputs}: invalid token ID at context {ctx}")

    local_runtime()
    checkpoint = resolve_checkpoint(model or target.model)
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            'Run in the asset\'s Hugging Face environment or run `pip install -e ".[cuda,hf]"`.'
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Reference capture requires a CUDA GPU and a CUDA-enabled PyTorch build.")

    def validate(config):
        if type(dims).from_hf(config) != dims:
            raise ValueError(f"checkpoint dimensions differ from {target.model}")

    hf = load_safetensors(
        checkpoint, device="cuda", dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="sdpa", trust_remote_code=False, strict=True, validate=validate,
    )
    # Record a Hub commit only when the resolved cache path identifies one.
    revision = checkpoint.name if checkpoint.parent.name == "snapshots" and re.fullmatch(
        r"[0-9a-f]{40}", checkpoint.name
    ) else None
    print(
        f"HF reference for {target.model} (batch {target.batch}), BF16 SDPA, "
        f"torch {torch.__version__}, transformers {transformers.__version__}, "
        f"Hub revision {revision or 'unknown'}, inputs SHA256 {digest}",
        file=sys.stderr,
    )
    payload = {}
    for ctx, case in cases.items():
        rows = []
        for prompt, token in zip(case["prompts"], case["tokens"], strict=True):
            # Match the H100 hybrid runner's full prefill. Each request owns a fresh cache.
            cache, _ = prefill(hf, prompt, last_only=target.model != "qwen3_8_27b")
            rows.append(reference_step(hf, cache, token, copy=False).cpu())
            del cache
        logits = torch.stack(rows)
        if logits.shape != (target.batch, dims.vocab) or not torch.isfinite(logits).all():
            raise ValueError(f"invalid HF logits at context {ctx}, expected finite [{target.batch}, {dims.vocab}]")
        payload[str(ctx)] = logits
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{inputs} changed during reference capture. Retry with the final inputs.")
    _publish(output, payload, force=force)
    return output
