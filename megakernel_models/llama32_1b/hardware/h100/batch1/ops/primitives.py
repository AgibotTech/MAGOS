"""Llama BF16 register pairs and warp MMA."""
import cutlass.cute as cute
from cutlass import Float32, Uint32
from cutlass.cutlass_dsl import dsl_user_op

from Megatemplate.copy import acquire_map, load_4d as fetch, store_4d as store_tile, wait_store


@dsl_user_op
def prefetch_weight(ptr, *, loc=None, ip=None):
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], 65536;",
                         read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def pack(lo, hi, *, loc=None, ip=None):
    return cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0},{$r1},{$r0};",
                                write_only_types=[Uint32], read_only_args=[lo, hi], loc=loc, ip=ip)


@dsl_user_op
def mma(a0, a1, a2, a3, b0, b1, x, y, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "{ .reg .f32 c,d; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0},{$w1},c,d},{{$r0},{$r1},{$r2},{$r3}},{{$r4},{$r5}},"
        "{{$r6},{$r7},0f00000000,0f00000000}; }",
        write_only_types=[Float32, Float32], read_only_args=[a0, a1, a2, a3, b0, b1, x, y],
        loc=loc, ip=ip)


@cute.jit
def tile_offset(row, col):
    # TMA 128-byte swizzle, relative to a 1024-byte-aligned stripe.
    return row * 64 + (col ^ ((row & 7) * 8))


@dsl_user_op
def load_matrix(ptr, transpose=False, *, loc=None, ip=None):
    op = "ldmatrix.sync.aligned.m8n8.x4" + (".trans" if transpose else "") + ".shared.b16"
    return cute.arch.inline_ptx(op + " {{$w0},{$w1},{$w2},{$w3}},[{$r0}];",
                                write_only_types=[Uint32] * 4, read_only_args=[ptr.toint()],
                                loc=loc, ip=ip)


@dsl_user_op
def unpack(word, *, loc=None, ip=None):
    return cute.arch.inline_ptx("{ shl.b32 {$w0},{$r0},16; and.b32 {$w1},{$r0},0xffff0000; }",
                                write_only_types=[Float32, Float32], read_only_args=[word],
                                loc=loc, ip=ip)


@dsl_user_op
def project_mma(a, b, c, d, x0, x1, low, high, *, initial, loc=None, ip=None):
    # CuTe 4.6 cannot lower the two zero accumulator operands in the first K step.
    args = [a, b, c, d, x0, x1]
    if initial:
        accum = "{0f00000000,0f00000000,0f00000000,0f00000000}"
    else:
        args.extend([low, high])
        accum = "{{$r6},0f00000000,{$r7},0f00000000}"
    return cute.arch.inline_ptx(
        "{ .reg .f32 c0,c1; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0},c0,{$w1},c1},{{$r0},{$r1},{$r2},{$r3}},{{$r4},{$r5}}," + accum + "; }",
        write_only_types=[Float32, Float32], read_only_args=args, loc=loc, ip=ip)
