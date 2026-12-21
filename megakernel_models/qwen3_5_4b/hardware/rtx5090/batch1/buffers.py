"""Dense BF16 text weights split at the operator's 32-bit addressing boundaries."""
from operator import attrgetter

import torch

from megakernel_models.buffers import Buffers, KVCache, hybrid_state, repoint, rope_tables, text_model
from megakernel_models.qwen3_5_4b.config import QwenDims
from .instructions import CounterLayout, PARTITIONS, partial_stride, OPROJ_CHUNKS, LIN_OUT_CHUNKS

INT32_LIMIT = 2 ** 31
MLP_GROUPS = 1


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


def _check(name, shape):
    if torch.Size(shape).numel() >= INT32_LIMIT:
        raise ValueError(f'{name} {tuple(shape)} needs Int64 coordinates; split it')


@torch.no_grad()
def build_buffers(model, dims: QwenDims, max_seq: int, device='cuda') -> Buffers:
    """Bind HF parameters directly into contiguous, Int32-addressable stacks."""
    dev = torch.device(device)
    text = text_model(model)
    layers = text.layers
    full, linear = dims.full_layers, dims.linear_layers
    all_layers = range(dims.layers)

    def stack(indices, *parameters):
        select = [attrgetter(name) for name in parameters]
        first = [get(layers[indices[0]]) for get in select]
        rows = [tensor.shape[0] for tensor in first]
        shape = (len(indices), sum(rows), *first[0].shape[1:])
        _check(parameters[0], shape)
        storage = torch.empty(shape, dtype=torch.bfloat16, device=dev)
        for row, index in zip(storage, indices):
            for get, target in zip(select, row.split(rows)):
                repoint(get(layers[index]), target)
        return storage

    def grouped(indices, name, groups):
        size = -(-len(indices) // groups)
        return tuple(stack(indices[start:start + size], name) for start in range(0, len(indices), size))

    def linear_projection(name):
        return stack(linear, "linear_attn." + name)

    groups = groups_for(len(linear), (dims.conv_dim, dims.hidden))
    weights = dict(
        w_qkv=stack(full, "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
        w_o=stack(full, "self_attn.o_proj.weight"),
        q_norm=stack(full, "self_attn.q_norm.weight"), k_norm=stack(full, "self_attn.k_norm.weight"),
        w_lin_qkv=grouped(linear, "linear_attn.in_proj_qkv.weight", groups),
        w_lin_z=linear_projection("in_proj_z.weight"),
        w_lin_b=linear_projection("in_proj_b.weight"), w_lin_a=linear_projection("in_proj_a.weight"),
        w_conv=linear_projection("conv1d.weight"), lin_a_log=linear_projection("A_log"),
        lin_dt_bias=linear_projection("dt_bias"), lin_norm=linear_projection("norm.weight"),
        w_lin_out=linear_projection("out_proj.weight"),
        ln_attn=stack(all_layers, "input_layernorm.weight"),
        ln_mlp=stack(all_layers, "post_attention_layernorm.weight"),
        w_gate=grouped(all_layers, "mlp.gate_proj.weight", MLP_GROUPS),
        w_up=grouped(all_layers, "mlp.up_proj.weight", MLP_GROUPS),
        w_down=grouped(all_layers, "mlp.down_proj.weight", MLP_GROUPS))
    model.to(dev)
    cos, sin = rope_tables(text, dims, max_seq, dev, multimodal=True)
    _check("k_cache", (len(full), dims.kv_heads, max_seq, dims.head_dim))
    kv = KVCache.allocate(1, len(full), dims.kv_heads, max_seq, dims.head_dim, dev)
    state = hybrid_state(dims, dev, batch=None, kv=kv, pitch=dims.linear_value_head_dim,
                         down_chunks=dims.n_down_chunks, mix_chunks=max(OPROJ_CHUNKS, LIN_OUT_CHUNKS),
                         counters=CounterLayout(dims), partitions=PARTITIONS, partial_stride=partial_stride(dims))
    return Buffers(owner=model, **weights, ln_final=text.norm.weight.detach(), w_lm=model.lm_head.weight.detach(),
                   rope_cos=cos, rope_sin=sin, **state)
