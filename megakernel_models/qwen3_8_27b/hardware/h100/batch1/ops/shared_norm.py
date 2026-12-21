"""Fused RMS normalization for projection tiles sharing a worker's cached row."""
from ...primitives import add_rn, mul_rn
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32

from ..instructions import NORM_CACHE_PAGE
from .events import RMS_BEGIN, RMS_END, SCRATCH_OUT, SCRATCH_RMS, mark

ROW, VEC = 5120, 8


class SharedNormRoles:
    @cute.jit
    def normalize_tile_input(self,ctx):
        """Reproduce the 512-thread RMS tree and publish one CTA-local BF16 row."""
        warp,lane=ctx.warp,ctx.lane
        if warp==0:mark(ctx,RMS_BEGIN)
        staged=ctx.page_tensor(16,BFloat16,cute.make_layout(ROW))
        partial=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(512))
        gamma = ctx.page_tensor(17,BFloat16,cute.make_layout(ROW))
        residual_regs = []
        gamma_regs = []
        accum=[Float32(0),Float32(0),Float32(0),Float32(0)]
        for j in cutlass.range_constexpr(3):
            offset=(lane+32*warp+512*j)*4
            # Duplicate a valid load for the unused high half of the third wave.
            safe = offset % ROW
            xv = cute.make_tensor(staged.iterator + safe,cute.make_layout(4))
            gv = cute.make_tensor(gamma.iterator + safe,cute.make_layout(4))
            xf, gf = cute.make_fragment_like(xv), cute.make_fragment_like(gv)
            cute.autovec_copy(xv,xf)
            cute.autovec_copy(gv,gf)
            residual_regs.append(xf)
            gamma_regs.append(gf)
            if offset < ROW:
                for k in cutlass.range_constexpr(4):
                    x=xf[k].to(Float32)
                    accum[k]=add_rn(accum[k],mul_rn(x,x))
        partial[warp*32+lane]=add_rn(add_rn(add_rn(accum[0],accum[1]),accum[2]),accum[3])
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        scale=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_RMS//4,cute.make_layout(1))
        if warp==0:
            v=[]
            for w in cutlass.range_constexpr(16):
                v.append(partial[32*w+lane])
            for level in cutlass.range_constexpr(4):
                half=8>>level
                for w in cutlass.range_constexpr(half):
                    v[w]=add_rn(v[w],v[w+half])
            ss=v[0]
            for i in cutlass.range_constexpr(5):
                ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
            if lane==0:
                scale[0]=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/ROW)),Float32(self.dims.eps)))
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        rstd=scale[0]
        out = ctx.page_tensor(NORM_CACHE_PAGE,BFloat16,cute.make_layout(ROW))
        for j in cutlass.range_constexpr(3):
            offset = (lane+32*warp+512*j)*4
            if offset < ROW:
                dst = cute.make_tensor(out.iterator+offset,cute.make_layout(4))
                xf, gf = residual_regs[j], gamma_regs[j]
                for k in cutlass.range_constexpr(4):
                    xf[k]=mul_rn(mul_rn(xf[k].to(Float32),rstd),add_rn(Float32(1),gf[k].to(Float32))).to(BFloat16)
                cute.autovec_copy(xf,dst)
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        if warp==0:mark(ctx,RMS_END)
