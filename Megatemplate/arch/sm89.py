"""Ada CTA barriers and 16-byte cp.async groups."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint64
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def mbarrier_arrive(ptr, arrive_count=1, *, loc=None, ip=None):
    # Only the final arrival may complete the phase.
    args = [ptr.toint()]
    code = "mbarrier.arrive.shared.b64 _, [{$r0}];"
    if arrive_count != 1:
        args.append(Int32(arrive_count - 1))
        code = "mbarrier.arrive.noComplete.shared.b64 _, [{$r0}], {$r1}; " + code
    cute.arch.inline_ptx(code, read_only_args=args, loc=loc, ip=ip)


@dsl_user_op
def mbarrier_wait(ptr, phase, *, loc=None, ip=None):
    cute.arch.inline_ptx(
        "{ .reg .pred ready; WAIT: mbarrier.test_wait.parity.shared.b64 ready, [{$r0}], {$r1};"
        " @!ready bra WAIT; }", read_only_args=[ptr.toint(), Int32(phase)], loc=loc, ip=ip)


@dsl_user_op
def _cp_async_chunk(dst_addr, src_addr, *, hint="", loc=None, ip=None):
    operands = "[{$r0}], [{$r1}], 16;"
    code = "cp.async.cg.shared.global"
    if hint == "evict_first":
        code = ("{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
                + code + ".L2::cache_hint [{$r0}], [{$r1}], 16, p; }")
    else:
        code += (".L2::" + hint if hint else "") + " " + operands
    cute.arch.inline_ptx(code, read_only_args=[Int32(dst_addr), Int64(src_addr)], loc=loc, ip=ip)


@cute.jit
def cp_async_row(dst, src, nbytes: cutlass.Constexpr, lane, lanes: cutlass.Constexpr,
                 hint: cutlass.Constexpr = ""):
    assert nbytes % 16 == 0
    for i in cutlass.range_constexpr((nbytes + 16 * lanes - 1) // (16 * lanes)):
        off = (i * lanes + lane) * 16
        if cutlass.const_expr((i + 1) * lanes * 16 <= nbytes):
            _cp_async_chunk(dst.toint() + off, src.toint() + Int64(off), hint=hint)
        elif off < nbytes:
            _cp_async_chunk(dst.toint() + off, src.toint() + Int64(off), hint=hint)


@cute.jit
def cp_async_g2s(dst, src, nbytes: cutlass.Constexpr, lane, hint: cutlass.Constexpr = ""):
    cp_async_row(dst, src, nbytes, lane, 32, hint)


@cute.jit
def cp_async_arrive(sem, lane, pending: cutlass.Constexpr = 0):
    # The issuing warp drains its own copies before publishing to other warps.
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(pending)
    cute.arch.sync_warp()
    if lane == 0:
        mbarrier_arrive(sem)


@cute.jit
def hinted_copy(dst, src):
    _cp_async_chunk(dst.toint(), src.toint(), hint="64B")


@dsl_user_op
def weight_cache_policy(priority: cutlass.Constexpr, *, loc=None, ip=None):
    op = "evict_last" if priority else "evict_first"
    return cute.arch.inline_ptx("createpolicy.fractional.L2::" + op + ".b64 {$w0}, 1.0;",
                                write_only_types=[Uint64], loc=loc, ip=ip)


@dsl_user_op
def copy_page_rows(dst, src, row_elements: cutlass.Constexpr, stride: cutlass.Constexpr,
                   rows: cutlass.Constexpr, policy, *, loc=None, ip=None):
    assert (2 * row_elements) % 512 == 0
    args = [dst.toint(), src.toint()]
    opcode = "cp.async.cg.shared.global"
    suffix = ", 16;"
    if policy is not None:
        opcode += ".L2::cache_hint"
        suffix = ", 16, {$r2};"
        args.append(policy)
    code = []
    for row in range(rows):
        for offset in range(0, 2 * row_elements, 512):
            doff = row * 2 * row_elements + offset
            soff = row * 2 * stride + offset
            code.append(f"{opcode} [{{$r0}}+{doff}], [{{$r1}}+{soff}]{suffix}")
    cute.arch.inline_ptx("\n".join(code), read_only_args=args, loc=loc, ip=ip)
