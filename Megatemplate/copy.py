"""SM90+ bulk and tensor-map transfers, plus single-line L2 prefetch on all targets.

For GMEM → SMEM, issue arrive_and_expect_tx once with the sum of all
16-byte aligned transfers. Consumers wait on the matching barrier phase.
Fence generic shared accesses before reusing storage via the async proxy.
"""
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op


@dsl_user_op
def bulk_g2s(dst: cute.Pointer, src: cute.Pointer, nbytes, mbar: cute.Pointer, *, cache_policy=None, loc=None, ip=None):
    """Issue a bulk copy with an optional PTX L2 eviction-priority hint."""
    op = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
    if cache_policy is None:
        asm = op + " [{$r0}], [{$r1}], {$r2}, [{$r3}];"
    else:
        if cache_policy not in ("evict_first", "evict_last"):
            raise ValueError(f"Unknown L2 eviction priority {cache_policy}")
        asm = (
            "{ .reg .b64 policy; "
            f"createpolicy.fractional.L2::{cache_policy}.b64 policy, 1.0; "
            + op + ".L2::cache_hint [{$r0}], [{$r1}], {$r2}, [{$r3}], policy; }"
        )
    cute.arch.inline_ptx(
        asm, read_only_args=[dst.toint(), src.toint(), cute.Int32(nbytes), mbar.toint()],
        loc=loc, ip=ip,
    )


def fence_proxy_async():
    """Order this thread's prior generic SMEM accesses before later async-proxy ones."""
    cute.arch.fence_proxy("async.shared", space="cta")


@dsl_user_op
def prefetch_l2(ptr: cute.Pointer, *, loc=None, ip=None):
    """prefetch.global.L2 [ptr]: start pulling the line holding ptr into L2.

    A hint: no completion, no ordering, results never depend on it.
    """
    cute.arch.inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def fence_dependency_global(*, loc=None, ip=None):
    """Order acquired global producer data before this thread's async loads."""
    cute.arch.fence_proxy("async.global", loc=loc, ip=ip)


@dsl_user_op
def bulk_s2g(dst, src, nbytes, *, loc=None, ip=None):
    """Commit after the last store in the group, then wait before reusing the page."""
    cute.arch.inline_ptx("cp.async.bulk.global.shared::cta.bulk_group [{$r0}], [{$r1}], {$r2};",
                         read_only_args=[dst.toint(), src.toint(), cute.Int32(nbytes)], loc=loc, ip=ip)


@dsl_user_op
def bulk_commit(*, loc=None, ip=None):
    cute.arch.inline_ptx("cp.async.bulk.commit_group;", loc=loc, ip=ip)


@dsl_user_op
def bulk_prefetch_l2(ptr: cute.Pointer, nbytes, *, loc=None, ip=None):
    """Hint a contiguous span. The hint has no completion event."""
    cute.arch.inline_ptx("cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};",
                         read_only_args=[ptr.toint(), cute.Int32(nbytes)], loc=loc, ip=ip)


@dsl_user_op
def load_4d(dst, desc, y, z, layer, barrier, *, loc=None, ip=None):
    cute.arch.inline_ptx(
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p, 1.0; "
        "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[{$r0}], [{$r1}, {0,{$r2},{$r3},{$r4}}], [{$r5}], p; }",
        read_only_args=[dst.toint(), desc.toint(), cute.Int32(y), cute.Int32(z), cute.Int32(layer), barrier.toint()],
        loc=loc, ip=ip)


@dsl_user_op
def acquire_map(desc, *, loc=None, ip=None):
    cute.arch.inline_ptx("fence.proxy.tensormap::generic.acquire.sys [{$r0}],128;",
                         read_only_args=[desc.toint()], loc=loc, ip=ip)


@dsl_user_op
def store_4d(desc, column, src, add=False, *, loc=None, ip=None):
    opcode = ("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.tile.bulk_group" if add
              else "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group")
    cute.arch.inline_ptx(
        "{ .reg .b64 p; createpolicy.fractional.L2::evict_last.b64 p, 1.0; "
        + opcode + ".L2::cache_hint [{$r0},{{$r1},0,0,0}],[{$r2}],p; cp.async.bulk.commit_group; }",
        read_only_args=[desc.toint(), column, src.toint()], loc=loc, ip=ip)


@dsl_user_op
def wait_store(read_only=False, *, loc=None, ip=None):
    wait = "cp.async.bulk.wait_group.read 0;" if read_only else "cp.async.bulk.wait_group 0;"
    cute.arch.inline_ptx(wait, loc=loc, ip=ip)
