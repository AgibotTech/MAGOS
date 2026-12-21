"""Weight-free model architecture descriptor normalized from generic HF configs."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import struct
from typing import Any

FULL = "full_attention"
LINEAR = "linear_attention"

# Minimal architectural defaults used ONLY when config.json omits explicit capability
# flags and no weight header or loaded module is available for introspection.
_DEFAULT_QK_NORM_TYPES = frozenset({"qwen3", "qwen3_5", "qwen3_5_text", "gemma3", "gemma3_text", "olmo2"})
_DEFAULT_PLUS_ONE_NORM_TYPES = frozenset({"qwen3_5", "qwen3_5_text", "gemma", "gemma2", "gemma3", "gemma3_text"})


@dataclass(frozen=True)
class RopeSpec:
    theta: float = 10000.0
    rotary_dim: int = 128
    partial_rotary_factor: float = 1.0
    rope_type: str = "default"
    scaling: dict[str, Any] = field(default_factory=dict)
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False


@dataclass(frozen=True)
class GdnSpec:
    key_heads: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel: int = 4
    state_dtype: str = "float32"

    @property
    def key_dim(self) -> int:
        return self.key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        return self.value_heads * self.value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def gqa(self) -> int:
        return self.value_heads // self.key_heads

    @property
    def state_elements(self) -> int:
        return self.value_heads * self.key_head_dim * self.value_head_dim


def _as_eos_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value if v is not None)
    return (int(value),)


def _config_to_dict(config: Any) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    if hasattr(config, "to_dict"):
        return config.to_dict()
    result = dict(vars(config))
    if "text_config" in result and not isinstance(result["text_config"], Mapping):
        result["text_config"] = _config_to_dict(result["text_config"])
    return result


def _read_safetensors_keys(path: Path) -> set[str]:
    """Read tensor names from a safetensors JSON header without loading weights."""
    with path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) < 8:
            return set()
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            return set()
        header = json.loads(stream.read(header_len).decode("utf-8"))
    return {k for k in header if k != "__metadata__"}


def _checkpoint_parameter_keys(directory: Path) -> set[str]:
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
            return set(weight_map.keys())
        except Exception:
            return set()
    keys: set[str] = set()
    for shard in sorted(directory.glob("*.safetensors")):
        try:
            keys.update(_read_safetensors_keys(shard))
        except Exception:
            continue
        if keys:
            break
    return keys


def _detect_qk_norm_from_keys(keys: set[str]) -> bool | None:
    if not keys:
        return None
    has_q = any(".q_norm." in k or k.endswith(".q_norm.weight") for k in keys)
    has_k = any(".k_norm." in k or k.endswith(".k_norm.weight") for k in keys)
    return has_q and has_k


@dataclass(frozen=True)
class ModelSpec:
    model_type: str
    hidden: int
    inter: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    eps: float
    architectures: tuple[str, ...] = ()
    is_multimodal: bool = False
    hidden_act: str = "silu"
    norm_style: str = "standard"
    qk_norm: bool = False
    attn_output_gate: bool = False
    tie_word_embeddings: bool = False
    layer_types: tuple[str, ...] = ()
    gdn: GdnSpec | None = None
    rope: RopeSpec = field(default_factory=RopeSpec)
    eos_token_ids: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, qk_norm_hint: bool | None = None) -> "ModelSpec":
        """Normalize any flat CausalLM, multimodal (text_config), or compact dims dict."""
        is_multimodal = isinstance(data.get("text_config"), Mapping) or "vision_config" in data
        text: Mapping[str, Any] = data["text_config"] if isinstance(data.get("text_config"), Mapping) else data

        if "hidden" in text and "hidden_size" not in text:
            hidden = int(text["hidden"])
            inter = int(text["inter"])
            layers = int(text["layers"])
            heads = int(text["heads"])
            kv_heads = int(text["kv_heads"])
            head_dim = int(text["head_dim"])
            vocab = int(text["vocab"])
            eps = float(text["eps"])
        else:
            hidden = int(text["hidden_size"])
            inter = int(text["intermediate_size"])
            layers = int(text["num_hidden_layers"])
            heads = int(text["num_attention_heads"])
            kv_heads = int(text.get("num_key_value_heads", heads))
            head_dim = int(text.get("head_dim") or (hidden // heads))
            vocab = int(text["vocab_size"])
            eps = float(text.get("rms_norm_eps", text.get("layer_norm_eps", 1e-6)))

        model_type = str(text.get("model_type") or data.get("model_type") or "")
        architectures = tuple(str(a) for a in (data.get("architectures") or text.get("architectures") or ()))
        hidden_act = str(text.get("hidden_act", "silu"))

        explicit_qk = next(
            (text[k] for k in ("qk_norm", "use_qk_norm", "qk_layernorm") if k in text and text[k] is not None),
            None,
        )
        if explicit_qk is not None:
            qk_norm = bool(explicit_qk)
        elif qk_norm_hint is not None:
            qk_norm = bool(qk_norm_hint)
        else:
            qk_norm = model_type in _DEFAULT_QK_NORM_TYPES

        explicit_norm = text.get("norm_style")
        if explicit_norm is not None:
            norm_style = str(explicit_norm)
        else:
            norm_style = "plus_one" if model_type in _DEFAULT_PLUS_ONE_NORM_TYPES else "standard"

        attn_output_gate = bool(text.get("attn_output_gate", False))
        tie_word_embeddings = bool(
            data.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        )

        raw_layer_types = text.get("layer_types")
        layer_types = tuple(str(t) for t in raw_layer_types) if raw_layer_types else (FULL,) * layers

        gdn = None
        if "linear_num_key_heads" in text or LINEAR in layer_types:
            gdn = GdnSpec(
                key_heads=int(text["linear_num_key_heads"]),
                value_heads=int(text["linear_num_value_heads"]),
                key_head_dim=int(text["linear_key_head_dim"]),
                value_head_dim=int(text["linear_value_head_dim"]),
                conv_kernel=int(text.get("linear_conv_kernel_dim", 4)),
            )

        rope_params = text.get("rope_parameters") if isinstance(text.get("rope_parameters"), Mapping) else {}
        rope_scaling = text.get("rope_scaling") if isinstance(text.get("rope_scaling"), Mapping) else {}
        merged_rope = {**rope_scaling, **rope_params}
        theta = float(merged_rope.get("rope_theta", text.get("rope_theta", 10000.0)))
        partial_factor = float(
            merged_rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0))
        )
        rotary_dim = int(round(head_dim * partial_factor))
        rope_type = str(merged_rope.get("rope_type") or merged_rope.get("type") or "default")
        mrope_section = tuple(int(x) for x in (merged_rope.get("mrope_section") or ()))
        mrope_interleaved = bool(merged_rope.get("mrope_interleaved", False))
        scaling_keys = {
            k: v
            for k, v in merged_rope.items()
            if k not in ("rope_theta", "partial_rotary_factor", "rope_type", "type", "mrope_section", "mrope_interleaved")
        }
        rope = RopeSpec(
            theta=theta,
            rotary_dim=rotary_dim,
            partial_rotary_factor=partial_factor,
            rope_type=rope_type,
            scaling=scaling_keys,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )

        eos = _as_eos_tuple(text.get("eos_token_id", data.get("eos_token_id")))
        return cls(
            model_type=model_type,
            architectures=architectures,
            is_multimodal=is_multimodal,
            hidden=hidden,
            inter=inter,
            layers=layers,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            vocab=vocab,
            eps=eps,
            hidden_act=hidden_act,
            norm_style=norm_style,
            qk_norm=qk_norm,
            attn_output_gate=attn_output_gate,
            tie_word_embeddings=tie_word_embeddings,
            layer_types=layer_types,
            gdn=gdn,
            rope=rope,
            eos_token_ids=eos,
        )

    @classmethod
    def from_json(cls, path: Path | str, *, qk_norm_hint: bool | None = None) -> "ModelSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), qk_norm_hint=qk_norm_hint)

    @classmethod
    def from_hf_config(cls, config: Any, *, qk_norm_hint: bool | None = None) -> "ModelSpec":
        return cls.from_dict(_config_to_dict(config), qk_norm_hint=qk_norm_hint)

    @classmethod
    def from_hf_model(cls, model: Any) -> "ModelSpec":
        """Build ModelSpec from a loaded HF nn.Module, introspecting module structure."""
        inner = getattr(model, "model", model)
        text = getattr(inner, "language_model", inner)
        layers = getattr(text, "layers", ())
        qk_norm_hint = None
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                qk_norm_hint = hasattr(attn, "q_norm") and hasattr(attn, "k_norm")
                break
        spec = cls.from_hf_config(model.config, qk_norm_hint=qk_norm_hint)
        if qk_norm_hint is not None and spec.qk_norm != qk_norm_hint:
            spec = replace(spec, qk_norm=qk_norm_hint)
        return spec

    @classmethod
    def from_checkpoint(cls, ref: str | Path, *, allow_download: bool = False) -> "ModelSpec":
        """Load ModelSpec from a local dir, config.json file, model alias, or HF repo ID."""
        candidate = Path(ref).expanduser()
        if candidate.is_file():
            return cls.from_json(candidate)
        from .config import MODELS, checkpoint as resolve_checkpoint, manifest
        from agent.paths import ROOT

        try:
            path = resolve_checkpoint(ref, allow_download=allow_download, verify_shards=False)
            config_file = path / "config.json"
            if config_file.is_file():
                hint = _detect_qk_norm_from_keys(_checkpoint_parameter_keys(path))
                return cls.from_json(config_file, qk_norm_hint=hint)
        except FileNotFoundError:
            if isinstance(ref, str) and Path(ref).name == ref and (MODELS / ref / "model.yaml").is_file():
                meta = manifest(ref)
                if "source_config" in meta:
                    return cls.from_json(ROOT / meta["source_config"])
                if "dims" in meta:
                    return cls.from_dict(dict(meta["dims"]))
            raise
        raise FileNotFoundError(f"missing config.json in checkpoint: {ref}")

    @property
    def is_hybrid(self) -> bool:
        return self.gdn is not None or LINEAR in self.layer_types

    @property
    def full_layers(self) -> tuple[int, ...]:
        if not self.layer_types:
            return tuple(range(self.layers))
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == FULL)

    @property
    def linear_layers(self) -> tuple[int, ...]:
        return tuple(i for i, kind in enumerate(self.layer_types) if kind == LINEAR)

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def q_gate_dim(self) -> int:
        return (2 if self.attn_output_gate else 1) * self.q_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_gate_dim + 2 * self.kv_dim

    @property
    def gqa(self) -> int:
        return self.heads // self.kv_heads

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def rotary_dim(self) -> int:
        return self.rope.rotary_dim

    def logical_decode_bytes(self, context: int, batch: int = 1, *, include_state: bool = False) -> int:
        """Exact logical decode byte count (BF16 projections/LM head + KV + embeddings)."""
        h = self.hidden
        full = len(self.full_layers)
        linear = len(self.linear_layers)
        per_full = (self.qkv_dim * h + h * self.q_dim) * 2
        per_linear = 0
        state_bytes = 0
        if self.gdn is not None and linear:
            g = self.gdn
            per_linear = ((g.conv_dim + g.value_dim + 2 * g.value_heads) * h + h * g.value_dim) * 2
            elem_bytes = 4 if g.state_dtype == "float32" else 2
            state_bytes = linear * (g.state_elements * elem_bytes + g.conv_dim * g.conv_kernel * 2)
        mlp = 3 * self.inter * h * 2
        weight_bytes = full * per_full + linear * per_linear + self.layers * mlp + self.vocab * h * 2
        kv_bytes_per_token = 2 * full * self.kv_dim * 2
        embedding_bytes = h * 2
        total = weight_bytes + batch * (kv_bytes_per_token * context + embedding_bytes)
        if include_state:
            total += batch * state_bytes
        return total
