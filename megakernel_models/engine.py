"""Download checkpoints, run HF prefill/reference steps, and manage decode backends."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from inspect import signature
import json
from pathlib import Path

from agent.paths import local_runtime
from .config import (
    Asset,
    MODELS,
    _NON_TEXT_PREFIXES,
    checkpoint as resolve_checkpoint,
    manifest,
)

_METADATA_PATTERNS = ["*.json", "*.txt", "*.jinja", "tokenizer.model", "LICENSE*", "README.md"]
_LOAD_OPTION_KEYS = ("local_files_only", "dtype", "verify_shards", "revision")
_LAYER_STATE_ATTRS = (
    "keys",
    "values",
    "conv_states",
    "recurrent_states",
    "cumulative_length",
    "is_initialized",
    "is_conv_states_initialized",
    "is_recurrent_states_initialized",
    "has_previous_state",
)


def split_load_options(options: dict) -> tuple[dict, dict]:
    """Partition checkpoint-loading kwargs from backend runtime kwargs."""
    load_opts = {k: v for k, v in options.items() if k in _LOAD_OPTION_KEYS}
    runtime_opts = {k: v for k, v in options.items() if k not in _LOAD_OPTION_KEYS}
    return load_opts, runtime_opts


def _is_auth_error(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in ("GatedRepoError", "RepositoryNotFoundError"):
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) in (401, 403)


def _text_shard_patterns(hub, repo_id: str, revision: str | None) -> list[str]:
    hf_hub_download = getattr(hub, "hf_hub_download", None)
    if hf_hub_download is None:
        return ["*.safetensors"]
    try:
        index_file = hf_hub_download(repo_id, "model.safetensors.index.json", revision=revision)
    except Exception as exc:
        if _is_auth_error(exc):
            raise
        return ["*.safetensors"]
    try:
        weight_map = json.loads(Path(index_file).read_text(encoding="utf-8")).get("weight_map", {})
    except Exception:
        return ["*.safetensors"]
    shards = sorted({
        shard for key, shard in weight_map.items() if not key.startswith(_NON_TEXT_PREFIXES)
    })
    return shards if shards else ["*.safetensors"]


def download(model: str, *, revision: str | None = None, output: str | Path | None = None, text_only: bool = True) -> Path:
    """Download a model by alias or HF repo ID into HF_HOME (or explicit output dir)."""
    if isinstance(model, str) and Path(model).name == model and (MODELS / model / "model.yaml").is_file():
        spec = manifest(model)
        repo_id = spec["model_id"]
        rev = revision or spec.get("revision")
    else:
        repo_id = str(model)
        rev = revision

    local_runtime()
    import huggingface_hub as hub

    try:
        weight_patterns = _text_shard_patterns(hub, repo_id, rev) if text_only else ["*.safetensors"]
        kwargs = dict(revision=rev, allow_patterns=[*_METADATA_PATTERNS, *weight_patterns])
        if output is not None:
            kwargs["local_dir"] = Path(output).expanduser()
        downloaded = hub.snapshot_download(repo_id, **kwargs)
    except Exception as exc:
        if _is_auth_error(exc):
            raise PermissionError(
                f"access denied for {repo_id!r}. Accept the repository license on Hugging Face "
                f"and run `hf auth login` (or set HF_TOKEN)."
            ) from exc
        raise
    if output is not None:
        return Path(output).expanduser().resolve()
    return Path(downloaded).resolve() if downloaded is not None else Path(repo_id)


def load_safetensors(
    model_dir,
    device="cpu",
    *,
    dtype=None,
    local_files_only: bool | None = None,
    validate=None,
    strict: bool = False,
    verify_shards: bool = True,
    revision: str | None = None,
    **options,
):
    """Load a local or cached safetensors checkpoint; keep on CPU when packing weights."""
    local_runtime()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, __version__

    if torch.cuda.is_available():
        torch.backends.cuda.enable_cudnn_sdp(False)
        if __version__.startswith("4."):
            torch.backends.cuda.enable_flash_sdp(False)

    local_only = True if local_files_only is None else bool(local_files_only)
    resolved = resolve_checkpoint(
        model_dir, revision=revision, allow_download=not local_only, verify_shards=verify_shards
    )
    if validate is not None:
        validate(AutoConfig.from_pretrained(resolved, local_files_only=local_only))

    dtype_key = "torch_dtype" if __version__.startswith("4.") else "dtype"
    if dtype is not None:
        options[dtype_key] = dtype
    elif "torch_dtype" not in options and "dtype" not in options:
        options[dtype_key] = torch.bfloat16
    elif dtype_key == "dtype" and "torch_dtype" in options:
        options["dtype"] = options.pop("torch_dtype")
    elif dtype_key == "torch_dtype" and "dtype" in options:
        options["torch_dtype"] = options.pop("dtype")

    model, info = AutoModelForCausalLM.from_pretrained(
        resolved,
        local_files_only=local_only,
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    if strict and any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"incomplete text checkpoint load: {info}")
    model.eval()
    return model if device is None or "device_map" in options else model.to(device)


def load_model(
    model_dir,
    device="cuda",
    *,
    local_files_only: bool | None = None,
    revision: str | None = None,
    verify_shards: bool = True,
    **options,
):
    """Load checkpoint weights and matching tokenizer."""
    local_only = True if local_files_only is None else bool(local_files_only)
    resolved = resolve_checkpoint(
        model_dir, revision=revision, allow_download=not local_only, verify_shards=verify_shards
    )
    model = load_safetensors(resolved, device, local_files_only=local_only, verify_shards=False, **options)
    from transformers import AutoTokenizer

    return model, AutoTokenizer.from_pretrained(resolved, local_files_only=local_only)


def _generate(model, tokenizer, prompts, max_new_tokens, stop_token_ids=None):
    """Run native Transformers greedy generation and return only new tokens."""
    import torch

    if not prompts:
        raise ValueError("expected at least one prompt")
    if len(prompts) > 1 and tokenizer.pad_token_id is None:
        return [_generate(model, tokenizer, [prompt], max_new_tokens, stop_token_ids)[0] for prompt in prompts]
    options = {}
    if stop_token_ids is not None:
        stops = _collect_stops(model, tokenizer, stop_token_ids)
        if stops:
            options["eos_token_id"] = sorted(stops)
    with torch.inference_mode():
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=len(prompts) > 1, padding_side="left"
        ).to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **options)
        return tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def forward(model, ids, *, cache=None, start=None, last_only=True):
    """Invoke model.forward with version-compatible logits_to_keep and cache_position args."""
    import torch

    params = signature(model.forward).parameters
    options = {}
    if last_only:
        for name in ("logits_to_keep", "num_logits_to_keep"):
            if name in params:
                options[name] = 1
                break
    if start is not None and "cache_position" in params:
        options["cache_position"] = torch.arange(start, start + ids.shape[1], device=ids.device)
    return model(ids, past_key_values=cache, use_cache=True, **options)


def prefill(model, input_ids, *, last_only=True):
    """Run HF prefill for one prompt and return (cache, first_greedy_token)."""
    import torch

    with torch.inference_mode():
        ids = torch.as_tensor(input_ids, device=model.device, dtype=torch.long).reshape(1, -1)
        out = forward(model, ids, last_only=last_only)
        return out.past_key_values, int(out.logits[0, -1].argmax())


def _clone_value(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_value(v) for v in value)
    return value


def _write_value(target, name, saved):
    import torch

    current = getattr(target, name, None)
    if isinstance(saved, torch.Tensor) and isinstance(current, torch.Tensor):
        if current.shape == saved.shape and current.dtype == saved.dtype and current.device == saved.device:
            current.copy_(saved)
            return
    if isinstance(saved, dict) and isinstance(current, dict) and current.keys() == saved.keys():
        for k, v in saved.items():
            cur = current[k]
            if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) and cur.shape == v.shape:
                cur.copy_(v)
            else:
                current[k] = _clone_value(v)
        return
    if isinstance(saved, list) and isinstance(current, list) and len(current) == len(saved):
        for i, v in enumerate(saved):
            cur = current[i]
            if isinstance(v, torch.Tensor) and isinstance(cur, torch.Tensor) and cur.shape == v.shape:
                cur.copy_(v)
            else:
                current[i] = _clone_value(v)
        return
    setattr(target, name, _clone_value(saved))


def capture_state(cache):
    """Snapshot cache metadata/state without full KV deepcopy."""
    if hasattr(cache, "layers"):
        layers = []
        for layer in cache.layers:
            entry = {}
            for name in _LAYER_STATE_ATTRS:
                if hasattr(layer, name):
                    entry[name] = _clone_value(getattr(layer, name))
            layers.append(entry)
        return ("layers", layers)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        seen = getattr(cache, "_seen_tokens", None)
        lengths = [k.shape[2] if k is not None else 0 for k in cache.key_cache]
        pos = seen if isinstance(seen, int) else (lengths[0] if lengths else 0)
        slots = []
        for k, v in zip(cache.key_cache, cache.value_cache):
            if k is not None and 0 <= pos < k.shape[2]:
                slots.append((pos, k[:, :, pos:pos + 1].detach().clone(), v[:, :, pos:pos + 1].detach().clone()))
            else:
                slots.append(None)
        return ("v4", seen, lengths, slots)
    return ("deepcopy", deepcopy(cache))


def restore_state(cache, snapshot):
    """Restore a cache to the state captured before a reference step."""
    import torch

    kind = snapshot[0]
    with torch.inference_mode():
        if kind == "layers":
            _, entries = snapshot
            if len(entries) != len(cache.layers):
                raise ValueError("state was captured from a different cache")
            for layer, entry in zip(cache.layers, entries):
                for name, saved in entry.items():
                    _write_value(layer, name, saved)
            return cache
        if kind == "v4":
            _, seen, lengths, slots = snapshot
            for i, (prev_len, slot) in enumerate(zip(lengths, slots)):
                k, v = cache.key_cache[i], cache.value_cache[i]
                if k is None:
                    continue
                if k.shape[2] != prev_len:
                    cache.key_cache[i] = k[:, :, :prev_len]
                    cache.value_cache[i] = v[:, :, :prev_len]
                elif slot is not None:
                    pos, saved_k, saved_v = slot
                    k[:, :, pos:pos + 1].copy_(saved_k)
                    v[:, :, pos:pos + 1].copy_(saved_v)
            if seen is not None and hasattr(cache, "_seen_tokens"):
                cache._seen_tokens = seen
            return cache
    return snapshot[1]


def reference_step(model, cache, token, *, copy=True):
    """Run one HF decode step; when copy=True, restore cache state in place."""
    import torch

    with torch.inference_mode():
        ids = torch.tensor([[token]], device=model.device, dtype=torch.long)
        if not copy:
            out = model(ids, past_key_values=cache, use_cache=True)
            return out.logits[0, -1].float()
        snapshot = capture_state(cache)
        if snapshot[0] == "deepcopy":
            out = model(ids, past_key_values=snapshot[1], use_cache=True)
            return out.logits[0, -1].float()
        try:
            out = model(ids, past_key_values=cache, use_cache=True)
            return out.logits[0, -1].float()
        finally:
            restore_state(cache, snapshot)


@contextmanager
def _shared_cache_sdpa(cache):
    import torch

    if not getattr(cache, "_disable_flash_sdp", False) or not torch.cuda.is_available():
        yield
        return
    prev_flash = torch.backends.cuda.flash_sdp_enabled()
    prev_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    try:
        yield
    finally:
        torch.backends.cuda.enable_flash_sdp(prev_flash)
        torch.backends.cuda.enable_cudnn_sdp(prev_cudnn)


def prefill_shared(model, bufs, input_ids, *, chunk=None):
    """Write one dense prompt into shared KV views via SharedKVCache."""
    import torch
    from .buffers import static_cache

    length = len(input_ids)
    if not 0 < length < bufs.k_cache.shape[2]:
        raise ValueError("prefill must leave room for a decode token")
    step = length if chunk is None else int(chunk)
    if step < 1:
        raise ValueError("prefill chunk must be positive")
    with torch.inference_mode():
        ids = torch.as_tensor(input_ids, device=bufs.pos.device, dtype=torch.long).reshape(1, length)
        bufs.k_cache.zero_()
        bufs.v_cache.zero_()
        cache = static_cache(model, bufs)
        with _shared_cache_sdpa(cache):
            for start in range(0, length, step):
                out = forward(model, ids[:, start:start + step], cache=cache, start=start)
        bufs.pos.fill_(length)
        return int(out.logits[0, -1].argmax())


def shared_reference_step(model, bufs, token, pos):
    """Run one HF decode step against shared dense KV buffers at position pos."""
    import torch
    from .buffers import static_cache

    with torch.inference_mode():
        ids = torch.tensor([[token]], device=bufs.pos.device, dtype=torch.long)
        cache = static_cache(model, bufs, pos)
        with _shared_cache_sdpa(cache):
            out = forward(model, ids, cache=cache, start=pos)
        return out.logits[0, -1].float()


def _collect_stops(model, tokenizer, extra=None) -> set[int]:
    stops: set[int] = set()
    for source in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
        extra,
    ):
        if source is None:
            continue
        if isinstance(source, (list, tuple, set)):
            stops.update(int(x) for x in source if x is not None)
        else:
            stops.add(int(source))
    return stops


class Engine:
    """Single loaded model with switchable HF / megakernel decode backends."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.decoder = None
        self._positions = self._caches = None

    @classmethod
    def from_pretrained(cls, checkpoint, *, asset=None, device="cuda", revision=None, **options):
        """Load safetensors once; when asset is given, bind the megakernel backend directly."""
        if asset is None:
            return cls(*load_model(checkpoint, device=device, revision=revision, **options))
        if device != "cuda":
            local_runtime()
            import torch

            selected = torch.device(device)
            if selected.type != "cuda":
                raise ValueError("megakernel assets require a CUDA device")
            if selected.index is not None and selected.index != torch.cuda.current_device():
                raise ValueError(
                    f"megakernel assets use the current CUDA device. Run loading and inference "
                    f"inside `with torch.cuda.device({selected.index}):` to select {selected}."
                )
        target = Asset.resolve(asset)
        load_opts, runtime_opts = split_load_options(options)
        if revision is not None:
            load_opts["revision"] = revision
        local_only = True if load_opts.get("local_files_only") is None else bool(load_opts["local_files_only"])
        resolved = resolve_checkpoint(
            checkpoint,
            revision=load_opts.get("revision"),
            allow_download=not local_only,
            verify_shards=load_opts.get("verify_shards", True),
        )
        decoder = target.load(resolved, **load_opts, **runtime_opts)
        engine = cls(decoder.model, decoder.tokenizer)
        engine.decoder = decoder
        return engine

    def use_megakernel(self, asset, **options):
        """Release any previous decoder cleanly, then attach a megakernel asset."""
        self.use_hf()
        target = Asset.resolve(asset)
        self.decoder = target.attach(self.model, self.tokenizer, **options)
        self._positions = self._caches = None
        return self

    def use_hf(self):
        """Detach megakernel buffers/parametrizations and resume native HF decode."""
        if self.decoder is not None and hasattr(self.decoder, "close"):
            self.decoder.close()
        self.decoder = self._positions = self._caches = None
        return self

    def close(self):
        self.use_hf()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def prefill(self, prompts):
        """Initialize one KV history per token-ID row and return greedy first tokens."""
        if not len(prompts) or any(not len(row) for row in prompts):
            raise ValueError("expected a nonempty batch of nonempty prompts")
        self._positions = self._caches = None
        if self.decoder is None:
            pairs = [prefill(self.model, row) for row in prompts]
            self._caches, tokens = zip(*pairs)
        else:
            tokens = self.decoder.prefill(prompts)
        self._positions = [len(row) for row in prompts]
        return list(tokens)

    def decode(self, tokens):
        """Append one token per request and return FP32 logits [batch, vocab]."""
        import torch

        if self._positions is None:
            raise RuntimeError("call prefill before decode")
        if len(tokens) != len(self._positions):
            raise ValueError("expected one token per request")
        if self.decoder is None:
            logits = torch.stack([
                reference_step(self.model, cache, token, copy=False)
                for cache, token in zip(self._caches, tokens)
            ])
        else:
            positions = self._positions[0] if len(tokens) == 1 else self._positions
            logits = self.decoder.step(tokens, positions).reshape(len(tokens), -1).float()
        self._positions = [p + 1 for p in self._positions]
        return logits

    def generate(self, prompts, max_new_tokens=32, *, stop_token_ids=None):
        """Greedy batched generation across any target batch size; returns new text per prompt."""
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts:
            raise ValueError("expected at least one prompt")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.decoder is None:
            self._positions = self._caches = None
            return _generate(self.model, self.tokenizer, prompts, max_new_tokens, stop_token_ids)

        rows = [list(self.tokenizer.encode(text)) for text in prompts]
        if any(not row for row in rows):
            raise ValueError("each prompt must encode to at least one token")
        capacity = self.decoder.bufs.cache.capacity
        if any(len(row) >= capacity or len(row) + max_new_tokens - 1 > capacity for row in rows):
            raise ValueError("requested generation exceeds KV capacity")

        stops = _collect_stops(self.model, self.tokenizer, stop_token_ids)
        batch = getattr(self.decoder, "batch", len(rows))
        pad_token = next(
            (int(t) for t in (getattr(self.tokenizer, "eos_token_id", None),
                              getattr(self.tokenizer, "pad_token_id", None),
                              rows[0][0]) if t is not None),
            rows[0][0],
        )

        outputs = []
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            active = len(chunk)
            padded = chunk + [[pad_token]] * (batch - active)
            tokens = self.prefill(padded)
            generated = [[] for _ in range(active)]
            done = [False] * active + [True] * (batch - active)
            for index in range(max_new_tokens):
                for i in range(active):
                    if not done[i]:
                        generated[i].append(tokens[i])
                        done[i] = tokens[i] in stops
                if all(done) or index + 1 == max_new_tokens:
                    break
                tokens = self.decode(tokens).argmax(-1).tolist()
            outputs.extend(generated)
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
