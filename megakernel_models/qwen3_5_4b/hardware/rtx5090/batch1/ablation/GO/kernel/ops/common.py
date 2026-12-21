"""Original BF16 rounding, vector loads and RMSNorm arithmetic."""
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32

VEC = 8

def _bf(x):
    """Round a Float32 to bf16 and back: the result of one HF bf16 tensor op."""
    return x.to(BFloat16).to(Float32)


@cute.jit
def load_vecs(vec: cute.Tensor, n: cutlass.Constexpr, lane):
    """Lane-strided 16B vectors of a 1-D bf16 tensor: vector lane + 32*j."""
    g = cute.zipped_divide(vec, (VEC,))
    frags = []
    for j in cutlass.range_constexpr(n):
        src = g[(None, lane + 32 * j)]
        f = cute.make_fragment_like(src)
        cute.autovec_copy(src, f)
        frags.append(f)
    return frags


@cute.jit
def store_vecs(vals, vec: cute.Tensor, lane):
    """Inverse of load_vecs for a list of bf16 TensorSSA values."""
    g = cute.zipped_divide(vec, (VEC,))
    for j in cutlass.range_constexpr(len(vals)):
        dst = g[(None, lane + 32 * j)]
        f = cute.make_fragment_like(dst)
        f.store(vals[j])
        cute.autovec_copy(f, dst)


@cute.jit
def stage_rms(x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, eps: cutlass.Constexpr, lane):
    """WHOLE WARP: out = HF RMSNorm(x) * w (bf16), x/w in GMEM, out in SMEM."""
    n = cute.size(x) // (32 * VEC)
    xs = load_vecs(x, n, lane)
    ws = load_vecs(w, n, lane)
    ss = Float32(0.0)
    for j in cutlass.range_constexpr(n):
        xf = xs[j].load().to(Float32)
        ss = ss + (xf * xf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
    ss = cute.arch.warp_reduction_sum(ss)
    rstd = cute.math.rsqrt(ss / cute.size(x) + eps)
    ys = []
    for j in cutlass.range_constexpr(n):
        normed = (xs[j].load().to(Float32) * rstd).to(BFloat16).to(Float32)
        ys.append((ws[j].load().to(Float32) * normed).to(BFloat16))
    store_vecs(ys, out, lane)

