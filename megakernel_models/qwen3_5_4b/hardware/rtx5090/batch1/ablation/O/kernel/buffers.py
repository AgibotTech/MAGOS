"""Qwen3.5-4B dense BF16 weights and hybrid decode buffers.

Stacking copies whole checkpoint matrices without transposing, packing or
changing element encoding. HF parameters point at the same stacked storage.
The tied embedding and LM head remain tied. Full attention owns BF16 KV;
linear attention owns BF16 convolution windows and FP32 recurrent states.
"""
from dataclasses import dataclass, fields
from typing import NamedTuple

import torch
from torch import Tensor

import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from megakernel_models.qwen3_5_4b.config import FULL, LINEAR, QwenDims
from .instructions import CounterLayout, PARTITIONS, partial_stride, OPROJ_CHUNKS, LIN_OUT_CHUNKS

INT32_LIMIT = 2 ** 31
# Layer groups per split stack. CuTe computes coordinate offsets in Int32, so a
# stack must stay below 2**31 elements; at these dimensions the MLP stacks
# (64 * 17408 * 5120 = 5.7e9) and the linear [q;k;v] projection (48 * 10240 *
# 5120 = 2.5e9) exceed it. `groups_for` derives the count; the layout is the
# same mechanism for every split stack, so nothing is special-cased.
MLP_GROUPS = 1


def layer_slot(dims, layer):
    """Row of `layer` inside the stack of its own kind."""
    kind = dims.layer_types[layer]
    same = dims.full_layers if kind == FULL else dims.linear_layers
    return same.index(layer)


def text_model(model):
    """The text decoder, whether the checkpoint was loaded text-only or multimodal.

    `Qwen3_5ForCausalLM` exposes `model.layers`; the multimodal
    `Qwen3_5ForConditionalGeneration` nests it under `model.language_model`.
    """
    inner = getattr(model, 'model', model)
    return getattr(inner, 'language_model', inner)


def groups_for(rows, tail, limit=INT32_LIMIT):
    """Fewest layer groups that keep each group below the Int32 element limit."""
    import math
    per_row = math.prod(tail)
    if per_row >= limit:
        raise ValueError(f'a single row of {tail} already exceeds Int32 coordinates')
    per_group = (limit - 1) // per_row
    return -(-rows // per_group)


def split_index(count, groups, position):
    """(group, row) of the `position`-th member of a `groups`-way split."""
    per = -(-count // groups)
    return position // per, position % per


def mlp_group(dims, layer):
    """(group index, row within the group) of a layer in the split MLP stacks."""
    return split_index(dims.layers, MLP_GROUPS, layer)


def linear_group(dims, layer):
    """(group, row) of a linear layer inside the split in-projection stack."""
    rows = len(dims.linear_layers)
    groups = groups_for(rows, (dims.conv_dim, dims.hidden))
    return split_index(rows, groups, dims.linear_layers.index(layer))


@dataclass
class QwenBuffers:
    # full-attention weights, stacked over dims.full_layers
    w_qkv: Tensor         # [F, qkv_dim, hidden]   rows: (q, gate) per head, then k, then v
    w_o: Tensor           # [F, hidden, q_dim]
    q_norm: Tensor        # [F, head_dim]
    k_norm: Tensor        # [F, head_dim]
    # linear-attention weights, stacked over dims.linear_layers
    w_lin_qkv: tuple      # groups x [n, conv_dim, hidden] (split for Int32 coordinates)
    w_lin_z: Tensor       # [N, value_dim, hidden]
    w_lin_b: Tensor       # [N, value_heads, hidden]
    w_lin_a: Tensor       # [N, value_heads, hidden]
    w_conv: Tensor        # [N, conv_dim, 1, conv_kernel] (depthwise, singleton in-channel)
    lin_a_log: Tensor     # [N, value_heads]
    lin_dt_bias: Tensor   # [N, value_heads]
    lin_norm: Tensor      # [N, value_head_dim]
    w_lin_out: Tensor     # [N, hidden, value_dim]
    # shared per-layer weights
    ln_attn: Tensor       # [L, hidden]
    ln_mlp: Tensor        # [L, hidden]
    w_gate: tuple         # MLP_GROUPS x [g, inter, hidden]
    w_up: tuple
    w_down: tuple         # MLP_GROUPS x [g, hidden, inter]
    # head
    ln_final: Tensor      # [hidden]
    w_lm: Tensor          # [vocab, hidden]
    rope_cos: Tensor      # [max_seq, rotary_dim] bf16
    rope_sin: Tensor
    # decode state
    k_cache: Tensor       # [F, kv_heads, max_seq, head_dim]
    v_cache: Tensor
    conv_state: Tensor    # [N, conv_dim, conv_kernel] bf16
    rec_state: Tensor     # [N, value_heads, key_head_dim, value_head_dim] fp32
    # activations
    hidden: Tensor        # [hidden] bf16 residual stream
    qkv_out: Tensor       # [qkv_dim] bf16 raw full-attention projections
    attn_out: Tensor      # [q_dim] bf16 gated attention output
    lin_qkv: Tensor       # [conv_dim] bf16 linear in-projection
    lin_conv_out: Tensor  # [conv_dim] bf16 post-conv, post-activation
    lin_z: Tensor         # [value_dim] bf16 gate
    lin_ba: Tensor        # [2, value_heads] fp32 beta and decay inputs
    lin_core: Tensor      # [value_dim] bf16 delta-rule output before the gated norm
    silu_out: Tensor      # [inter] bf16
    down_part: Tensor     # [n_down_chunks, hidden] fp32
    mix_part: Tensor      # [max(OPROJ_CHUNKS, LIN_OUT_CHUNKS), hidden] fp32
    logits: Tensor        # [vocab] fp32
    bar: Tensor           # int32 [CounterLayout.size], zeroed before every step
    pos: Tensor           # int32 [1]
    attn_partial: Tensor  # fp32 [F, kv_heads, partitions, partial_stride]


QwenGlobals = NamedTuple('QwenGlobals', [(f.name, object) for f in fields(QwenBuffers)] + [('kv_maps', object)])


def kv_tensor_maps(bufs):
    """Packed 128B tensor maps for each K/V strided partition, outside the step."""
    import ctypes
    from cuda.bindings import driver as cu
    from .ops.attention import KV_TOKENS
    maps = bytearray()
    for tensor in (bufs.k_cache, bufs.v_cache):
        layers, heads, length, width = tensor.shape
        assert tensor.is_contiguous() and length % PARTITIONS == 0
        row_bytes = width * tensor.element_size()
        for part in range(PARTITIONS):
            status, descriptor = cu.cuTensorMapEncodeTiled(
                cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3,
                tensor.data_ptr() + part * row_bytes,
                list(map(cu.cuuint64_t, (width, length // PARTITIONS, layers * heads))),
                list(map(cu.cuuint64_t, (PARTITIONS * row_bytes, length * row_bytes))),
                list(map(cu.cuuint32_t, (width, KV_TOKENS, 1))),
                list(map(cu.cuuint32_t, (1, 1, 1))),
                cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
                cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
            if int(status):
                raise RuntimeError(f'encoding strided KV tensor map: {status}')
            maps.extend(ctypes.string_at(descriptor.getPtr(), 128))
    return torch.frombuffer(maps, dtype=torch.uint8).to(bufs.k_cache.device)


def to_cute(bufs: QwenBuffers) -> QwenGlobals:
    def convert(value):
        if isinstance(value, tuple):
            return tuple(from_dlpack(v, assumed_align=16) for v in value)
        return from_dlpack(value, assumed_align=16)
    bufs._kv_maps = kv_tensor_maps(bufs)
    return QwenGlobals(kv_maps=convert(bufs._kv_maps), **{f.name: convert(getattr(bufs, f.name)) for f in fields(bufs)})


def _repoint(param: torch.nn.Parameter, dst: Tensor) -> None:
    dst.copy_(param.data)
    param.data = dst


def _check(name, shape):
    if torch.Size(shape).numel() >= INT32_LIMIT:
        raise ValueError(f'{name} {tuple(shape)} needs Int64 coordinates; split it')


@torch.no_grad()
def build_buffers(model, dims: QwenDims, max_seq: int, device='cuda') -> QwenBuffers:
    """Stack weights (re-pointing HF params), move the model, allocate the rest.

    Pass the HF model while it is still on the CPU: weights are copied straight
    into the stacked GPU tensors, so the GPU peak equals the final footprint.
    """
    dev, bf16, f32 = torch.device(device), torch.bfloat16, torch.float32
    H, D, I = dims.hidden, dims.head_dim, dims.inter
    text = text_model(model)
    layers = text.layers
    full, linear = dims.full_layers, dims.linear_layers
    F, N = len(full), len(linear)
    zeros = lambda *shape, dtype=bf16: torch.zeros(*shape, dtype=dtype, device=dev)

    def stack(name, shape, items):
        _check(name, shape)
        dst = zeros(*shape)
        for row, (layer, params) in enumerate(items):
            for param, index in params(layers[layer], row):
                _repoint(param, dst[index])
        torch.cuda.empty_cache()
        return dst

    q, kv = dims.q_gate_dim, dims.kv_dim
    w_qkv = stack('w_qkv', (F, dims.qkv_dim, H), [
        (L, lambda x, r: [(x.self_attn.q_proj.weight, (r, slice(0, q))),
                          (x.self_attn.k_proj.weight, (r, slice(q, q + kv))),
                          (x.self_attn.v_proj.weight, (r, slice(q + kv, None)))]) for L in full])
    w_o = stack('w_o', (F, H, dims.q_dim), [(L, lambda x, r: [(x.self_attn.o_proj.weight, (r,))]) for L in full])
    q_norm = stack('q_norm', (F, D), [(L, lambda x, r: [(x.self_attn.q_norm.weight, (r,))]) for L in full])
    k_norm = stack('k_norm', (F, D), [(L, lambda x, r: [(x.self_attn.k_norm.weight, (r,))]) for L in full])

    lin = lambda attr: [(L, (lambda a: lambda x, r: [(eval(f'x.linear_attn.{a}'), (r,))])(attr)) for L in linear]
    def split_stack(name, count, members, shape_tail, write):
        """Stack `members` into the fewest Int32-safe groups of `shape_tail` rows."""
        groups = groups_for(count, shape_tail)
        per = -(-count // groups)
        out = []
        for g in range(groups):
            rows = members[g * per:(g + 1) * per]
            shape = (len(rows), *shape_tail)
            _check(f'{name}[{g}]', shape)
            dst = zeros(*shape)
            for row, layer in enumerate(rows):
                write(layers[layer], dst, row)
            torch.cuda.empty_cache()
            out.append(dst)
        return tuple(out)

    w_lin_qkv = split_stack('w_lin_qkv', N, linear, (dims.conv_dim, H),
                            lambda x, dst, row: _repoint(x.linear_attn.in_proj_qkv.weight, dst[row]))
    w_lin_z = stack('w_lin_z', (N, dims.linear_value_dim, H), lin('in_proj_z.weight'))
    w_lin_b = stack('w_lin_b', (N, dims.linear_value_heads, H), lin('in_proj_b.weight'))
    w_lin_a = stack('w_lin_a', (N, dims.linear_value_heads, H), lin('in_proj_a.weight'))
    # conv1d weight is [conv_dim, 1, kernel] (depthwise, groups == channels);
    # the stack drops the singleton input-channel axis.
    w_conv = stack('w_conv', (N, dims.conv_dim, 1, dims.conv_kernel),
                   [(L, lambda x, r: [(x.linear_attn.conv1d.weight, (r,))]) for L in linear])
    lin_a_log = stack('lin_a_log', (N, dims.linear_value_heads), lin('A_log'))
    lin_dt_bias = stack('lin_dt_bias', (N, dims.linear_value_heads), lin('dt_bias'))
    lin_norm = stack('lin_norm', (N, dims.linear_value_head_dim), lin('norm.weight'))
    w_lin_out = stack('w_lin_out', (N, H, dims.linear_value_dim), lin('out_proj.weight'))

    ln_attn = stack('ln_attn', (dims.layers, H),
                    [(L, lambda x, r: [(x.input_layernorm.weight, (r,))]) for L in range(dims.layers)])
    ln_mlp = stack('ln_mlp', (dims.layers, H),
                   [(L, lambda x, r: [(x.post_attention_layernorm.weight, (r,))]) for L in range(dims.layers)])

    if groups_for(dims.layers, (I, H)) > MLP_GROUPS:
        raise ValueError('MLP_GROUPS is too small for these dimensions')
    all_layers = list(range(dims.layers))
    per = -(-dims.layers // MLP_GROUPS)
    def mlp_stack(name, shape_tail, pick):
        out = []
        for g in range(MLP_GROUPS):
            members = all_layers[g * per:(g + 1) * per]
            shape = (len(members), *shape_tail)
            _check(f'{name}[{g}]', shape)
            dst = zeros(*shape)
            for row, layer in enumerate(members):
                _repoint(pick(layers[layer]), dst[row])
            torch.cuda.empty_cache()
            out.append(dst)
        return tuple(out)
    w_gate = mlp_stack('w_gate', (I, H), lambda x: x.mlp.gate_proj.weight)
    w_up = mlp_stack('w_up', (I, H), lambda x: x.mlp.up_proj.weight)
    w_down = mlp_stack('w_down', (H, I), lambda x: x.mlp.down_proj.weight)

    model.to(dev)  # embedding, lm_head, final norm and buffers

    # RoPE tables: partial rotary, so each row is rotary_dim wide (the duplicated
    # half-table that apply_rotary_pos_emb consumes). The model's mRoPE takes
    # (3, batch, positions) for the temporal/height/width grids. In text-only
    # decode all three carry the same token position, and then the mrope
    # recomposition leaves the table equal to ordinary RoPE *bitwise in bf16*
    # (measured; it differs in fp32 only by the output's bf16 rounding). With
    # differing grids the table genuinely changes, so this equivalence is a
    # property of text-only decode, not of the model. See
    # tests/test_config_qwen3_5_4b.py.
    pos_ids = torch.arange(max_seq, device=dev)[None, None].expand(3, 1, -1)
    cos, sin = text.rotary_emb(torch.empty(1, dtype=bf16, device=dev), pos_ids)
    cos, sin = [t.reshape(-1, t.shape[-1])[:max_seq].contiguous().to(bf16) for t in (cos, sin)]
    if cos.shape[1] != dims.rotary_dim:
        raise ValueError(f'RoPE table width {cos.shape[1]} != rotary_dim {dims.rotary_dim}')

    k_cache = zeros(F, dims.kv_heads, max_seq, D)
    _check('k_cache', k_cache.shape)
    return QwenBuffers(
        w_qkv=w_qkv, w_o=w_o, q_norm=q_norm, k_norm=k_norm,
        w_lin_qkv=w_lin_qkv, w_lin_z=w_lin_z, w_lin_b=w_lin_b, w_lin_a=w_lin_a,
        w_conv=w_conv, lin_a_log=lin_a_log, lin_dt_bias=lin_dt_bias, lin_norm=lin_norm,
        w_lin_out=w_lin_out, ln_attn=ln_attn, ln_mlp=ln_mlp,
        w_gate=w_gate, w_up=w_up, w_down=w_down,
        ln_final=text.norm.weight.data, w_lm=model.lm_head.weight.data,
        rope_cos=cos, rope_sin=sin,
        k_cache=k_cache, v_cache=zeros(F, dims.kv_heads, max_seq, D),
        conv_state=zeros(N, dims.conv_dim, dims.conv_kernel),
        rec_state=zeros(N, dims.linear_value_heads, dims.linear_key_head_dim,
                        dims.linear_value_head_dim, dtype=f32),
        hidden=zeros(H), qkv_out=zeros(dims.qkv_dim), attn_out=zeros(dims.q_dim),
        lin_qkv=zeros(dims.conv_dim), lin_conv_out=zeros(dims.conv_dim),
        lin_z=zeros(dims.linear_value_dim), lin_ba=zeros(2, dims.linear_value_heads, dtype=f32),
        lin_core=zeros(dims.linear_value_dim),
        silu_out=zeros(I), down_part=zeros(dims.n_down_chunks, H, dtype=f32),
        mix_part=zeros(max(OPROJ_CHUNKS, LIN_OUT_CHUNKS), H, dtype=f32),
        logits=zeros(dims.vocab, dtype=f32),
        bar=zeros(CounterLayout(dims).size, dtype=torch.int32),
        pos=zeros(1, dtype=torch.int32),
        attn_partial=zeros(F, dims.kv_heads, PARTITIONS, partial_stride(dims), dtype=f32),
    )
