"""Qwen3.8-27B (``model_type: qwen3_5``) dimensions, read from the HF config.

Text-only decode. The model is a hybrid: of 64 layers, every 4th is full
softmax attention (16 of them) and the rest are gated-delta linear attention
(48). Both layer types carry the same dense SwiGLU MLP.

hidden 5120, intermediate 17408, vocab 248320, LM head untied.
full attention: 24 q heads, 4 kv heads, head_dim 256, an output gate (q_proj
emits 2x q_dim), QK-RMSNorm and partial RoPE over the first 64 dims.
linear attention: 16 key heads and 48 value heads of 128, a width-4 causal
depthwise conv over [q; k; v], and a per-head recurrent state.

Vision tower and MTP head exist in the checkpoint and are not part of this
text-only decode; `check_text_only` rejects a config whose text path differs
from what the operators implement.
"""
from dataclasses import dataclass

FULL, LINEAR = 'full_attention', 'linear_attention'


@dataclass(frozen=True)
class QwenDims:
    hidden: int
    inter: int
    layers: int
    heads: int                 # full-attention query heads
    kv_heads: int
    head_dim: int
    vocab: int
    eps: float
    layer_types: tuple         # one of FULL / LINEAR per layer
    partial_rotary_factor: float
    rope_theta: float
    linear_key_heads: int
    linear_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    conv_kernel: int

    @classmethod
    def from_hf(cls, config) -> "QwenDims":
        text = getattr(config, 'text_config', config)
        rope = getattr(text, 'rope_parameters', None) or {}
        return cls(
            hidden=text.hidden_size,
            inter=text.intermediate_size,
            layers=text.num_hidden_layers,
            heads=text.num_attention_heads,
            kv_heads=text.num_key_value_heads,
            head_dim=text.head_dim,
            vocab=text.vocab_size,
            eps=text.rms_norm_eps,
            layer_types=tuple(text.layer_types),
            partial_rotary_factor=float(
                rope.get('partial_rotary_factor', getattr(text, 'partial_rotary_factor', 1.0))
            ),
            rope_theta=float(rope.get('rope_theta', getattr(text, 'rope_theta', 10000.0))),
            linear_key_heads=text.linear_num_key_heads,
            linear_value_heads=text.linear_num_value_heads,
            linear_key_head_dim=text.linear_key_head_dim,
            linear_value_head_dim=text.linear_value_head_dim,
            conv_kernel=text.linear_conv_kernel_dim,
        )

    @classmethod
    def from_dict(cls, data) -> "QwenDims":
        """Read either HF config keys or the compact dataclass field names."""
        if 'hidden' in data:
            values = {name: data[name] for name in cls.__dataclass_fields__}
            values['layer_types'] = tuple(values['layer_types'])
            return cls(**values)
        from types import SimpleNamespace

        def wrap(value):
            return SimpleNamespace(**value) if isinstance(value, dict) else value
        return cls.from_hf(SimpleNamespace(**{k: wrap(v) for k, v in data.items()}))

    @classmethod
    def from_json(cls, path) -> "QwenDims":
        import json
        from pathlib import Path
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- full attention ---------------------------------------------- #
    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def q_gate_dim(self) -> int:
        """q_proj emits the query and its output gate."""
        return 2 * self.q_dim

    @property
    def qkv_dim(self) -> int:
        """One fused [q; gate; k; v] row block per token."""
        return self.q_gate_dim + 2 * self.kv_dim

    @property
    def gqa(self) -> int:
        return self.heads // self.kv_heads

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def rotary_dim(self) -> int:
        """RoPE covers only the leading fraction of each head."""
        return int(self.head_dim * self.partial_rotary_factor)

    # ---- linear attention -------------------------------------------- #
    @property
    def linear_key_dim(self) -> int:
        return self.linear_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_value_heads * self.linear_value_head_dim

    @property
    def conv_dim(self) -> int:
        """Channels of the depthwise conv: [q; k; v] of the linear path."""
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def linear_gqa(self) -> int:
        return self.linear_value_heads // self.linear_key_heads

    @property
    def state_elements(self) -> int:
        """Recurrent state of one layer: one [k_dim, v_dim] matrix per v head."""
        return self.linear_value_heads * self.linear_key_head_dim * self.linear_value_head_dim

    # ---- layer bookkeeping -------------------------------------------- #
    @property
    def full_layers(self) -> tuple:
        return tuple(i for i, t in enumerate(self.layer_types) if t == FULL)

    @property
    def linear_layers(self) -> tuple:
        return tuple(i for i, t in enumerate(self.layer_types) if t == LINEAR)

    @property
    def down_chunk(self) -> int:
        """Intermediate columns per down-projection split."""
        if self.inter % 2:
            raise ValueError(f'intermediate {self.inter} must be even to split')
        return self.inter // self.n_down_chunks

    @property
    def n_down_chunks(self) -> int:
        return 4


def check_text_only(config) -> None:
    """Fail loudly on a checkpoint whose text path this backend does not implement."""
    text = getattr(config, 'text_config', config)
    if getattr(text, 'model_type', '') not in ('qwen3_5_text', 'qwen3_5'):
        raise ValueError(f'expected a qwen3_5 text config, got {getattr(text, "model_type", None)!r}')
    if not getattr(text, 'attn_output_gate', False):
        raise ValueError('this backend implements the gated attention output of qwen3_5')
    if set(text.layer_types) - {FULL, LINEAR}:
        raise ValueError(f'unknown layer types {set(text.layer_types) - {FULL, LINEAR}}')
    if getattr(text, 'tie_word_embeddings', False):
        raise ValueError('tied embeddings are not implemented')
    if text.hidden_act != 'silu':
        raise ValueError(f'MLP activation {text.hidden_act} is not SiLU')


Dimensions = QwenDims
