"""Build tensor maps for BF16 weights, KV and activations, and the FP32 residual."""

import ctypes


def encode(tensor, dims, strides, box, *, swizzled=True):
    import torch
    from cuda.bindings import driver as cu

    if (
        not tensor.is_cuda
        or not tensor.is_contiguous()
        or tensor.dtype not in (torch.bfloat16, torch.float32)
        or (swizzled and tensor.dtype != torch.bfloat16)
    ):
        raise ValueError("Expected contiguous CUDA storage with BF16 swizzled tiles")
    status, desc = cu.cuTensorMapEncodeTiled(
        (
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
            if tensor.dtype == torch.bfloat16
            else cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32
        ),
        4,
        tensor.data_ptr(),
        list(map(cu.cuuint64_t, dims)),
        list(map(cu.cuuint64_t, strides)),
        list(map(cu.cuuint32_t, box)),
        list(map(cu.cuuint32_t, [1] * 4)),
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        (
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
            if swizzled
            else cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE
        ),
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if int(status):
        raise ValueError(f"TMA descriptor {dims}, {strides}, {box}: {status}")
    return ctypes.string_at(desc.getPtr(), 128)


def tensor_maps(g, residual):
    import torch

    maps = []
    packed_weights = []
    for w in (
        g.qkv_proj_weights,
        g.o_proj_weights,
        g.up_proj_weights,
        g.gate_proj_weights,
        g.down_proj_weights,
        g.lm_head_weights,
    ):
        rows, cols = w.shape[-2:]
        layers = w.numel() // (rows * cols)
        packed = (
            w.reshape(layers, rows // 16, 16, cols // 64, 64)
            .transpose(2, 3)
            .contiguous()
        )
        offsets = torch.arange(64, device=w.device) ^ (
            (torch.arange(16, device=w.device)[:, None] & 7) * 8
        )
        packed = packed.gather(-1, offsets.expand_as(packed))
        packed_weights.append(packed)
        maps.append(
            encode(
                packed,
                [64, 16, cols // 64, layers * (rows // 16)],
                [128, 2048, 32 * cols],
                [64, 16, 32, 1],
            )
        )
    for kv in (g.k_cache, g.v_cache):
        layers, batch, tokens, heads, dim = kv.shape
        assert (batch, heads, dim) == (1, 8, 64)
        maps.append(
            encode(
                kv,
                [dim, tokens, heads, layers],
                [heads * dim * 2, dim * 2, tokens * heads * dim * 2],
                [64, 16, 1, 1],
            )
        )
    for out in (
        residual,
        g.post_ln_rope_q,
        g.k_cache,
        g.v_cache,
        g.silu_out,
        g.logits,
        g.attn_out,
    ):
        size = out.numel()
        maps.append(
            encode(
                out,
                [size, 1, 1, 1],
                [size * out.element_size()] * 3,
                [64 if out is g.attn_out else 16, 1, 1, 1],
                swizzled=False,
            )
        )
    return packed_weights, torch.tensor(
        list(b"".join(maps)), dtype=torch.uint8, device=g.logits.device
    )


def interleave_rotary(x):
    """Pair corresponding channels of the two HF RoPE halves."""
    return x.unflatten(-1, (2, -1)).transpose(-2, -1).flatten(-2)


def bind_hf_weights(model, max_seq):
    """Expose HF weights in the row order consumed by the latency operators."""
    from types import SimpleNamespace
    import torch
    from megakernel_models.buffers import KVCache, text_model
    from ....config import LlamaDims

    dims = LlamaDims.from_hf(model.config)
    if dims != LlamaDims(2048, 8192, 16, 32, 8, 64, 128256, 1e-5) or max_seq != 16384:
        raise ValueError("expected the published Llama-3.2-1B latency dimensions")
    model.to("cuda").eval()
    text = text_model(model)
    device = model.device

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(*shape, device=device, dtype=dtype)

    def rotary_rows(linear):
        heads = linear.weight.view(-1, dims.head_dim, dims.hidden)
        return interleave_rotary(heads.transpose(1, 2)).transpose(1, 2).reshape_as(linear.weight)

    def qkv(attention):
        return torch.cat((rotary_rows(attention.q_proj), rotary_rows(attention.k_proj),
                          attention.v_proj.weight))

    def stack(select):
        return torch.stack([select(layer).weight for layer in text.layers])

    cos, sin = text.rotary_emb(zeros(1, dtype=torch.float32), torch.arange(max_seq, device=device)[None])
    # TMA consumes contiguous [layer, batch, token, head, channel] storage.
    keys, values = (zeros(dims.layers, 1, max_seq, dims.kv_heads, dims.head_dim) for _ in range(2))
    return SimpleNamespace(
        qkv_proj_weights=torch.stack([qkv(layer.self_attn) for layer in text.layers]),
        o_proj_weights=stack(lambda layer: layer.self_attn.o_proj),
        up_proj_weights=stack(lambda layer: layer.mlp.up_proj),
        gate_proj_weights=stack(lambda layer: layer.mlp.gate_proj),
        down_proj_weights=stack(lambda layer: layer.mlp.down_proj),
        attn_ln_weights=stack(lambda layer: layer.input_layernorm),
        mlp_ln_weights=stack(lambda layer: layer.post_attention_layernorm),
        lm_head_weights=model.lm_head.weight, lm_head_norm_weights=text.norm.weight,
        k_cache=keys, v_cache=values, cache=KVCache(*(t.permute(1, 0, 3, 2, 4) for t in (keys, values))),
        rope_cos=interleave_rotary(cos[0]), rope_sin=interleave_rotary(sin[0]),
        hidden_states=zeros(dims.hidden), post_ln_rope_q=zeros(dims.hidden),
        attn_out=zeros(dims.hidden), silu_out=zeros(dims.inter), logits=zeros(dims.vocab),
        barriers=zeros(dims.layers, 10, dims.heads + 2 * dims.kv_heads, dtype=torch.int32),
        pos_id=0, rms_norm_eps=dims.eps, skip_attn_reduction=True)
