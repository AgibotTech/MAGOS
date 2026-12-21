"""Build immutable tensor maps over the original stacked BF16 weights and KV."""

import ctypes


def encode(tensor, dims, strides, box, *, swizzled=True):
    import torch
    from cuda.bindings import driver as cu

    if not tensor.is_cuda or not tensor.is_contiguous() or tensor.dtype != torch.bfloat16:
        raise ValueError("TMA requires contiguous BF16 Hazy storage")
    status, desc = cu.cuTensorMapEncodeTiled(
        cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        4,
        tensor.data_ptr(),
        list(map(cu.cuuint64_t, dims)),
        list(map(cu.cuuint64_t, strides)),
        list(map(cu.cuuint32_t, box)),
        list(map(cu.cuuint32_t, [1] * 4)),
        cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
        if swizzled
        else cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
        cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
        cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if int(status):
        raise ValueError(f"TMA descriptor {dims}, {strides}, {box}: {status}")
    return ctypes.string_at(desc.getPtr(), 128)


def tensor_maps(g):
    import torch

    maps = []
    for w in (
        g.qkv_proj_weights,
        g.o_proj_weights,
        g.up_proj_weights,
        g.gate_proj_weights,
        g.down_proj_weights,
        g.lm_head_weights,
    ):
        rows, cols = w.shape[-2:]
        # Each 16-KiB page is eight K64 stripes, each containing sixteen rows.
        maps.append(
            encode(
                w,
                [64, rows, cols // 64, w.numel() // (rows * cols)],
                [cols * 2, 128, rows * cols * 2],
                [64, 16, 8, 1],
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
        g.hidden_states,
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
                [size * 2] * 3,
                [64 if out is g.attn_out else 16, 1, 1, 1],
                swizzled=False,
            )
        )
    return torch.tensor(list(b"".join(maps)), dtype=torch.uint8, device=g.logits.device)
