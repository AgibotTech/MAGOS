"""Tensor allocation, shared HF KV views, RoPE tables, and operator buffer layouts."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace
from typing import NamedTuple

import torch


def text_model(model):
    inner = getattr(model, "model", model)
    return getattr(inner, "language_model", inner)


def layer_kv(cache, index):
    """Return (keys, values) for one attention layer across Transformers v4 and v5."""
    if hasattr(cache, "layers"):
        layer = cache.layers[index]
        return layer.keys, layer.values
    return cache.key_cache[index], cache.value_cache[index]


def _make_shared_kv_cache(keys: torch.Tensor, values: torch.Tensor, position: int):
    from transformers import cache_utils

    capacity = keys.shape[2]

    if hasattr(cache_utils, "CacheLayerMixin"):
        class _SharedLayer(cache_utils.CacheLayerMixin):
            is_sliding = False

            def __init__(self, k, v, start_pos):
                super().__init__()
                self.keys = k
                self.values = v
                self.is_initialized = True
                self.max_cache_len = capacity
                self.cumulative_length = start_pos

            def lazy_initialization(self, key_states, value_states=None):
                pass

            def update(self, key_states, value_states, cache_kwargs=None):
                pos = cache_kwargs.get("cache_position") if cache_kwargs else None
                if pos is None:
                    n = key_states.shape[-2]
                    pos = torch.arange(self.cumulative_length, self.cumulative_length + n, device=key_states.device)
                self.keys.index_copy_(2, pos, key_states)
                self.values.index_copy_(2, pos, value_states)
                self.cumulative_length = int(pos[-1].item()) + 1
                # Return a zero-copy active prefix view so v5 causal masking ignores trailing zeros.
                return self.keys[:, :, :self.cumulative_length], self.values[:, :, :self.cumulative_length]

            def get_seq_length(self):
                return self.cumulative_length

            def get_max_cache_shape(self):
                return self.max_cache_len

            def get_max_length(self):
                return self.max_cache_len

            def get_mask_sizes(self, query_length):
                q_len = int(query_length.shape[0]) if torch.is_tensor(query_length) else int(query_length)
                return self.cumulative_length + q_len, 0

        class _SharedKVCacheV5(cache_utils.Cache):
            def __init__(self):
                layers = [_SharedLayer(k[None], v[None], position) for k, v in zip(keys, values)]
                super().__init__(layers=layers)

        return _SharedKVCacheV5()

    class _SharedKVCacheV4(cache_utils.Cache):
        # Transformers v4 omits the explicit 4D mask for generic Cache subclasses,
        # which lets SDPA dispatch FlashAttention instead of MemEff.
        _disable_flash_sdp = True

        def __init__(self):
            super().__init__()
            self.key_cache = [k[None] for k in keys]
            self.value_cache = [v[None] for v in values]
            self._seen_tokens = position
            self._max_len = capacity

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            pos = cache_kwargs.get("cache_position") if cache_kwargs else None
            if pos is None:
                n = key_states.shape[-2]
                pos = torch.arange(self._seen_tokens, self._seen_tokens + n, device=key_states.device)
            self.key_cache[layer_idx].index_copy_(2, pos, key_states)
            self.value_cache[layer_idx].index_copy_(2, pos, value_states)
            end = int(pos[-1].item()) + 1
            if layer_idx == len(self.key_cache) - 1:
                self._seen_tokens = end
            return self.key_cache[layer_idx][:, :, :end], self.value_cache[layer_idx][:, :, :end]

        def get_seq_length(self, layer_idx=0):
            return self._seen_tokens

        def get_max_cache_shape(self):
            return self._max_len

    return _SharedKVCacheV4()


def static_cache(model, bufs, position: int = 0):
    """Bind a zero-copy Transformers v4/v5 Cache to [layer, head, token, channel] views."""
    keys, values = bufs.k_cache, bufs.v_cache
    capacity = keys.shape[2]
    if not 0 <= position < capacity or keys.shape != values.shape:
        raise ValueError("invalid KV views or cache position")
    return _make_shared_kv_cache(keys, values, position)


SharedKVCache = static_cache


def build_rope_tables(
    spec,
    max_seq: int,
    device: torch.device | str = "cuda",
    *,
    dtype: torch.dtype = torch.bfloat16,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build standalone RoPE (cos, sin) tables [max_seq, rotary_dim] without Transformers."""
    rope = spec.rope
    dim = rope.rotary_dim
    base = float(rope.theta)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    attention_scaling = 1.0

    if rope.rope_type == "default":
        pass
    elif rope.rope_type == "llama3":
        factor = float(rope.scaling["factor"])
        low_factor = float(rope.scaling["low_freq_factor"])
        high_factor = float(rope.scaling["high_freq_factor"])
        old_ctx = float(rope.scaling["original_max_position_embeddings"])
        low_wavelen = old_ctx / low_factor
        high_wavelen = old_ctx / high_factor
        wavelen = 2.0 * math.pi / inv_freq
        inv_freq_llama = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - low_factor) / (high_factor - low_factor)
        smoothed = (1.0 - smooth) * inv_freq_llama / factor + smooth * inv_freq_llama
        is_medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
        inv_freq = torch.where(is_medium, smoothed, inv_freq_llama)
    elif rope.rope_type == "linear":
        inv_freq = inv_freq / float(rope.scaling["factor"])
    else:
        raise NotImplementedError(f"unsupported rope_type {rope.rope_type!r}")

    dev = torch.device(device)
    inv_freq = inv_freq.to(device=dev, dtype=torch.float32)
    positions = torch.arange(max_seq, device=dev, dtype=torch.float32)
    freqs = positions[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = (emb.cos() * attention_scaling).to(dtype=dtype)
    sin = (emb.sin() * attention_scaling).to(dtype=dtype)
    if interleaved:
        half = dim // 2
        cos = torch.stack((cos[..., :half], cos[..., half:]), dim=-1).flatten(-2)
        sin = torch.stack((sin[..., :half], sin[..., half:]), dim=-1).flatten(-2)
    return cos.contiguous(), sin.contiguous()


@lru_cache(None)
def _globals(names):
    return NamedTuple("KernelGlobals", [(name, object) for name in names])


class KVCache(NamedTuple):
    """Logical [request, layer, head, position, channel] KV views shared with decode."""
    keys: torch.Tensor
    values: torch.Tensor

    @classmethod
    def allocate(cls, batch, layers, heads, capacity, width, device, *, padding=0, pair_pitch=None):
        if pair_pitch is not None:
            if pair_pitch < 2 * width or padding:
                raise ValueError("invalid KV pair pitch")
            data = torch.zeros(
                layers, batch, heads, capacity, pair_pitch, device=device, dtype=torch.bfloat16
            ).transpose(0, 1)
            return cls(data[..., :width], data[..., width:2 * width])
        shape = (batch, layers, heads, capacity, width + padding)
        return cls(*(torch.zeros(shape, device=device, dtype=torch.bfloat16)[..., :width] for _ in range(2)))

    @property
    def capacity(self):
        return self.keys.shape[-2]

    def request(self, index):
        if not 0 <= index < self.keys.shape[0]:
            raise IndexError(index)
        return self.keys[index], self.values[index]


class Buffers(SimpleNamespace):
    """Own kernel tensor storage, expose CuTe globals, and run cleanup hooks on close."""

    def __init__(self, *, cache, owner=None, indexed=False, cleanup=None, **tensors):
        super().__init__(**tensors)
        self.cache = cache
        self._owner = owner
        self._indexed = indexed
        self._names = tuple(tensors)
        self._cleanup = list(cleanup) if cleanup else []

    def to_cute(self):
        from cutlass.cute.runtime import from_dlpack

        def convert(x):
            if isinstance(x, tuple):
                return tuple(convert(t) for t in x)
            view = from_dlpack(x, assumed_align=16)
            if self._indexed and x.numel() > 2**31 - 1:
                return view.mark_layout_dynamic()
            return view

        return _globals(self._names)(*(convert(getattr(self, k)) for k in self._names))

    @property
    def batch(self):
        return self.pos.numel()

    @property
    def max_seq(self):
        return self.cache.capacity

    def request_kv(self, request):
        return self.cache.request(request)

    def close(self):
        """Free KV/workspace tensors before running reversible weight-restore callbacks."""
        for name in self._names:
            if hasattr(self, name):
                delattr(self, name)
        self.cache = None
        self._owner = None
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        callbacks, self._cleanup = self._cleanup, []
        for fn in reversed(callbacks):
            fn()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()


def repoint(param, dst):
    if param.shape != dst.shape or param.dtype != dst.dtype:
        raise ValueError("weight layout must preserve shape and dtype")
    dst.copy_(param.data)
    param.data = dst


def rope_tables(text, dims, max_seq, device, *, multimodal=False):
    positions = torch.arange(max_seq, device=device)[None]
    if multimodal:
        positions = positions[None].expand(3, 1, -1)
    cos, sin = text.rotary_emb(torch.empty(1, dtype=torch.bfloat16, device=device), positions)
    if multimodal and cos.shape[-1] != dims.rotary_dim:
        raise ValueError("rotary table width differs from model configuration")
    return tuple(t.reshape(-1, t.shape[-1])[:max_seq].contiguous().bfloat16() for t in (cos, sin))


def stack_dense_weights(text, d, counters, device, *, qk_norm, joint_norms):
    layers = text.layers
    weights = {}

    def stack(name, members):
        groups = [members(layer) for layer in layers]
        widths = [m.weight.shape[0] for m in groups[0]]
        dest = torch.empty(
            len(layers), sum(widths), *groups[0][0].weight.shape[1:], device=device, dtype=torch.bfloat16
        )
        for row, group in zip(dest, groups):
            for view, module in zip(row.split(widths), group):
                repoint(module.weight, view)
        weights[name] = dest
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    stack("w_qkv", lambda l: (l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj))
    stack("w_o", lambda l: (l.self_attn.o_proj,))
    stack("w_gu", lambda l: (l.mlp.gate_proj, l.mlp.up_proj))
    stack("w_down", lambda l: (l.mlp.down_proj,))
    if joint_norms:
        norms = weights["norms"] = torch.empty(counters.norm_rows(), d.hidden, dtype=torch.bfloat16, device=device)
        for i, layer in enumerate(layers):
            repoint(layer.input_layernorm.weight, norms[counters.norm_row(i, "attn")])
            repoint(layer.post_attention_layernorm.weight, norms[counters.norm_row(i, "mlp")])
        repoint(text.norm.weight, norms[counters.norm_row(0, "final")])
    else:
        stack("ln_attn", lambda l: (l.input_layernorm,))
        stack("ln_mlp", lambda l: (l.post_attention_layernorm,))
    if qk_norm:
        stack("q_norm", lambda l: (l.self_attn.q_norm,))
        stack("k_norm", lambda l: (l.self_attn.k_norm,))
    return weights


def weight_pointer_tables(model, device, *, separate, qk_norm=False):
    def addr(module):
        w = module.weight
        if w.dtype != torch.bfloat16 or not w.is_contiguous() or w.data_ptr() % 16:
            raise ValueError("address tables require contiguous, aligned BF16 weights")
        return w.data_ptr()

    def table(rows):
        return torch.tensor(rows, dtype=torch.int64, device=device)

    model.to(device)
    text = text_model(model)
    addr(model.lm_head)
    projections, norms = [], []
    for l in text.layers:
        a, m = l.self_attn, l.mlp
        projections.append([addr(x) for x in (a.q_proj, a.k_proj, a.v_proj, a.o_proj,
                                              m.gate_proj, m.up_proj, m.down_proj)])
        norms.extend((addr(l.input_layernorm), addr(l.post_attention_layernorm)))
    norms.append(addr(text.norm))
    if not separate:
        return dict(projection_ptrs=table(projections), norm_ptrs=table(norms))
    result = dict(
        w_qkv=table([p[:3] for p in projections]),
        w_o=table([p[3] for p in projections]),
        w_gu=table([p[4:6] for p in projections]),
        w_down=table([p[6] for p in projections]),
        norms=table(norms),
    )
    if qk_norm:
        result["q_norm"] = table([addr(l.self_attn.q_norm) for l in text.layers])
        result["k_norm"] = table([addr(l.self_attn.k_norm) for l in text.layers])
    return result


@dataclass(frozen=True)
class DenseLayout:
    """Projection storage and reduction workspaces for dense decode operators."""
    weights: str = "stack"
    qk_norm: bool = False
    partial_dtype: torch.dtype | None = None
    normalized: bool = False
    norm_batch_first: bool = False
    output_partials: bool = False
    tail: tuple = ()
    partitions: int | None = None

    @torch.no_grad()
    def build(self, model, d, max_seq, ops, device="cuda"):
        b, h = ops.BATCH, d.hidden
        counters = ops.CounterLayout(d)
        if self.partial_dtype and max_seq % 16:
            raise ValueError("per-request KV capacity must be a multiple of 16 rows")

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(*shape, device=device, dtype=dtype)

        text = text_model(model)
        indexed = self.weights != "stack"
        if self.weights in ("addresses", "separate_addresses"):
            data = weight_pointer_tables(
                model, device, separate=self.weights == "separate_addresses", qk_norm=self.qk_norm
            )
        elif self.weights in ("stack", "joint_norms"):
            data = stack_dense_weights(
                text, d, counters, device, qk_norm=self.qk_norm, joint_norms=self.weights == "joint_norms"
            )
            model.to(device)
            if self.weights == "stack":
                data["ln_final"] = text.norm.weight.data
        else:
            raise ValueError(f"unknown projection storage {self.weights}")
        if self.tail:
            data = dict(tail_sums=torch.empty(self.tail, device=device, dtype=torch.float32), **data)
        cos, sin = rope_tables(text, d, max_seq, device)
        flat = (d.layers, d.kv_heads, b * max_seq, d.head_dim)
        key, value = zeros(*flat), zeros(*flat)
        cache = KVCache(*(t.unflatten(2, (b, max_seq)).movedim(2, 0) for t in (key, value)))
        data.update(w_lm=model.lm_head.weight.data, rope_cos=cos, rope_sin=sin,
                    k_cache=key, v_cache=value, hidden=zeros(b, h))
        if indexed:
            data["normed"] = zeros(b, h)
        if self.normalized:
            data["normalized"] = zeros(b, h)
        data.update(qkv_out=zeros(b, d.qkv_dim), attn_out=zeros(b, d.q_dim), silu_out=zeros(b, d.inter))
        if self.output_partials:
            data.update(
                o_part=zeros(counters.o_chunks, b, h, dtype=torch.float32),
                down_part=zeros(counters.down_chunks, b, h, dtype=torch.float32),
            )
        data["logits"] = zeros(b, d.vocab, dtype=torch.float32)
        if self.partial_dtype:
            for name, op, width in (
                ("qkv", ops.OP_QKV, d.qkv_dim),
                ("o", ops.OP_OPROJ, h),
                ("ug", ops.OP_UPGATE, 2 * d.inter),
                ("down", ops.OP_DOWN, h),
                ("lm", ops.OP_LMHEAD, d.vocab),
            ):
                data[name + "_part"] = zeros(ops.chunks(d, op), b, width, dtype=self.partial_dtype)
            axes = (b, h // ops.ROWS) if self.norm_batch_first else (h // ops.ROWS, b)
            data["norm_stats"] = zeros(ops.norm_sites(d), *axes, dtype=torch.float32)
        return Buffers(
            cache=cache,
            owner=model,
            indexed=indexed,
            **data,
            bar=zeros(counters.size, dtype=torch.int32),
            pos=zeros(b, dtype=torch.int32),
            attn_partial=zeros(
                d.layers, d.kv_heads, b, self.partitions or ops.PARTITIONS, ops.partial_stride(d), dtype=torch.float32
            ),
        )


def hybrid_state(
    d, device, *, batch, kv, pitch, down_chunks, mix_chunks,
    counters, partitions, partial_stride, normalized=False, tile=1,
):
    """Allocate hybrid KV, conv/recurrent state, and activation workspaces."""
    prefix = () if batch is None else (batch,)
    h, n = d.hidden, len(d.linear_layers)

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(*prefix, *shape, dtype=dtype, device=device)

    def activation(width):
        if tile == 1:
            return zeros(width)
        if width % tile or batch is None:
            raise ValueError("tiled activations require a batch and complete tiles")
        return torch.zeros(width // tile, batch, tile, dtype=torch.bfloat16, device=device)

    if pitch < d.linear_value_head_dim:
        raise ValueError("recurrent pitch is too small")
    key, value = kv.request(0) if batch is None else kv
    state = dict(
        cache=kv,
        k_cache=key,
        v_cache=value,
        conv_state=zeros(n, d.conv_dim, d.conv_kernel),
        rec_state=zeros(
            n, d.linear_value_heads, d.linear_key_head_dim, pitch, dtype=torch.float32
        )[..., :d.linear_value_head_dim],
    )
    if normalized:
        state["normalized"] = activation(h)
    state.update(
        hidden=zeros(h),
        qkv_out=zeros(d.qkv_dim),
        attn_out=activation(d.q_dim),
        lin_qkv=zeros(d.conv_dim),
        lin_conv_out=zeros(d.conv_dim),
        lin_z=zeros(d.linear_value_dim),
        lin_ba=zeros(2, d.linear_value_heads, dtype=torch.float32),
        lin_core=activation(d.linear_value_dim),
        silu_out=activation(d.inter),
        down_part=zeros(down_chunks, h, dtype=torch.float32),
        mix_part=zeros(mix_chunks, h, dtype=torch.float32),
        logits=zeros(d.vocab, dtype=torch.float32),
        bar=torch.zeros(counters.size, dtype=torch.int32, device=device),
        pos=torch.zeros(batch or 1, dtype=torch.int32, device=device),
        attn_partial=zeros(len(d.full_layers), d.kv_heads, partitions, partial_stride, dtype=torch.float32),
    )
    return state
