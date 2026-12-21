"""CTA barriers selected at CuTe trace time."""
import cutlass
import cutlass.cute as cute

from . import sm89


@cute.jit
def wait(hw, ptr, phase):
    if cutlass.const_expr(hw.device.compute_capability >= (9, 0)):
        cute.arch.mbarrier_wait(ptr, phase)
    else:
        sm89.mbarrier_wait(ptr, phase)


@cute.jit
def arrive(hw, ptr, arrive_count: cutlass.Constexpr = 1):
    if cutlass.const_expr(hw.device.compute_capability >= (9, 0)):
        cute.arch.mbarrier_arrive(ptr, arrive_count=arrive_count)
    else:
        sm89.mbarrier_arrive(ptr, arrive_count)


@cute.jit
def init_fence(hw):
    if cutlass.const_expr(hw.device.compute_capability >= (9, 0)):
        cute.arch.mbarrier_init_fence()


@cute.jit
def shared_fence(hw):
    if cutlass.const_expr(hw.device.compute_capability >= (9, 0)):
        cute.arch.fence_proxy("async.shared", space="cta")
