"""Qwen H100 loads and arithmetic shared across batch sizes."""
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Uint32
from cutlass.cutlass_dsl import dsl_user_op


@cute.jit
def weight_ptr(model, layer, slot):
    return cute.make_ptr(BFloat16, model.weight_addresses[layer, slot],
                         cute.AddressSpace.gmem, assumed_align=16)


@dsl_user_op
def load_a(ptr, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{$w0},{$w1},{$w2},{$w3}}, [{$r0}];",
        write_only_types=[Uint32] * 4, read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def load_b(ptr, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{$w0},{$w1}}, [{$r0}];",
        write_only_types=[Uint32] * 2, read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def load_b_trans(ptr, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{$w0},{$w1}}, [{$r0}];",
        write_only_types=[Uint32] * 2, read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def round_bf(x, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "{ .reg .b16 rb; cvt.rn.bf16.f32 rb, {$r0}; cvt.f32.bf16 {$w0}, rb; }",
        write_only_types=[Float32], read_only_args=[x], loc=loc, ip=ip)


@dsl_user_op
def log_approx(x, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "{ .reg .f32 lg; lg2.approx.ftz.f32 lg, {$r0}; mul.rn.f32 {$w0}, lg, 0f3f317218; }",
        write_only_types=[Float32], read_only_args=[Float32(x)], loc=loc, ip=ip)


@dsl_user_op
def load_partial_cg(address, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ld.global.cg.f32 {$w0}, [{$r0}];",
        write_only_types=[Float32], read_only_args=[address], loc=loc, ip=ip)


@dsl_user_op
def load_partial_vector(address, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ld.global.cg.v4.f32 {{$w0},{$w1},{$w2},{$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4, read_only_args=[address], loc=loc, ip=ip)


def round_bf16(x):
    """Round to BF16 once, then return FP32 for the next arithmetic operation."""
    return x.to(Float32).to(BFloat16).to(Float32)


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


@dsl_user_op
def add_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "add.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


@dsl_user_op
def fma_rn(a, b, c, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b), Float32(c)], loc=loc, ip=ip)


@dsl_user_op
def reciprocal_rn(x, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "div.rn.f32 {$w0}, 0f3f800000, {$r0};",
        write_only_types=[Float32], read_only_args=[Float32(x)], loc=loc, ip=ip)


@dsl_user_op
def mma_16816(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0}, {$w1}, {$w2}, {$w3}}, {{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, "
        "{{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3], loc=loc, ip=ip)
