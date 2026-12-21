"""Address each original HF parameter in its native BF16 row-major storage."""
import cutlass.cute as cute
import cutlass
from cutlass import BFloat16, Int32


@cute.jit
def parameter(address):
    return cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)


@cute.jit
def qkv_row(model, dims, layer, row):
    section = Int32(0)
    offset = row
    if row >= dims.q_dim + dims.kv_dim:
        section = Int32(2)
        offset = row - dims.q_dim - dims.kv_dim
    elif row >= dims.q_dim:
        section = Int32(1)
        offset = row - dims.q_dim
    return parameter(model.w_qkv[layer, section]) + offset * dims.hidden


@cute.jit
def gate_up_row(model, dims, layer, row):
    return parameter(model.w_gu[layer, row // dims.inter]) + (row % dims.inter) * dims.hidden


@cute.jit
def address_slot(slot, index):
    return cute.make_ptr(cutlass.Int64, (slot.instruction.data_ptr() + 24 + index * 2).toint(),
                         cute.AddressSpace.smem, assumed_align=8)
