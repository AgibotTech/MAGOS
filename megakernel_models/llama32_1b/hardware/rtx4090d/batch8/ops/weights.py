"""Pointers into the original, row-major HF projection matrices."""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Int32


@cute.jit
def projection(model, layer, matrix):
    return cute.make_ptr(BFloat16, model.projection_ptrs[layer, matrix],
                         cute.AddressSpace.gmem, assumed_align=16)


@cute.jit
def qkv_row(model, layer, row, dims: cutlass.Constexpr):
    local = row
    matrix = Int32(0)
    if row >= dims.q_dim + dims.kv_dim:
        matrix, local = Int32(2), row - dims.q_dim - dims.kv_dim
    elif row >= dims.q_dim:
        matrix, local = Int32(1), row - dims.q_dim
    return projection(model, layer, matrix) + local * dims.hidden
