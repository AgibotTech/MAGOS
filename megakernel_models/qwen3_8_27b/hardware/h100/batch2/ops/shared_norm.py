"""Shared full RMS normalization for two request rows, once per boundary."""
from ...primitives import add_rn, mul_rn, weight_ptr
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.sync import wait_header,signal_tile
from ..instructions import BATCH,W_CHUNK,W_LAYER
from .events import *
ROW,VEC,ROW_BYTES,NORM_PAGE=5120,8,10240,2

class SharedNormRoles:
    @cute.jit
    def norm_init(self,ctx):
        cute.arch.mbarrier_init(ctx.sem(MV_INPUT),1)
        cute.arch.mbarrier_init(ctx.sem(MV_CONST),1)
        cute.arch.mbarrier_init(ctx.sem(MV_DONE),16)
        return Int32(3)

    @cute.jit
    def shared_rms_in_place(self,ctx,model):
        warp,lane=ctx.warp,ctx.lane
        if warp==0:mark(ctx,RMS_BEGIN)
        cute.arch.mbarrier_wait(ctx.sem(MV_CONST),0)
        rstd=self.shared_rstd(ctx,model)
        scales=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_RMS//4,cute.make_layout(BATCH))
        if warp<BATCH and lane==0:scales[warp]=rstd
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        w=cute.zipped_divide(ctx.page_tensor(NORM_PAGE,BFloat16,cute.make_layout(ROW)),(VEC,))
        for b in cutlass.range_constexpr(BATCH):
            x=cute.zipped_divide(ctx.page_tensor(b,BFloat16,cute.make_layout(ROW)),(VEC,))
            y=cute.zipped_divide(model.normalized[(b,None)],(VEC,))
            for j in cutlass.range_constexpr(2):
                v=warp*40+lane+32*j
                if lane+32*j<40:
                    xf=cute.make_fragment_like(x[(None,v)]);wf=cute.make_fragment_like(w[(None,v)])
                    cute.autovec_copy(x[(None,v)],xf);cute.autovec_copy(w[(None,v)],wf)
                    for k in cutlass.range_constexpr(VEC):
                        xf[k]=mul_rn(mul_rn(xf[k].to(Float32),scales[b]),add_rn(Float32(1),wf[k].to(Float32))).to(BFloat16)
                    cute.autovec_copy(xf,y[(None,v)])
        cute.arch.sync_warp()
        if lane==0:ctx.finish_page(NORM_PAGE,1)
        if warp==0:mark(ctx,RMS_END)

    @cute.jit
    def shared_rstd(self,ctx,model):
        """Eight physical warps per request cover sixteen virtual Torch warps.

        Each lane combines virtual warps w and w+8, then the first warp reduces
        remaining offsets4,2,1 followed by the original ascending lane shuffles.
        Staged input loads preserve every RN operation and BF16 boundary.
        """
        warp,lane=ctx.warp,ctx.lane
        request,local_warp=warp//8,warp%8
        staged=ctx.page_tensor(request,BFloat16,cute.make_layout(ROW))
        partial=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(512))
        virtual=[]
        for v in cutlass.range_constexpr(2):
            accum=[Float32(0),Float32(0),Float32(0),Float32(0)]
            for j in cutlass.range_constexpr(3):
                offset=(lane+32*(local_warp+8*v)+512*j)*4
                if offset<ROW:
                    vector=cute.make_tensor(staged.iterator+offset,cute.make_layout(4))
                    values=cute.make_fragment_like(vector)
                    cute.autovec_copy(vector,values)
                    for k in cutlass.range_constexpr(4):
                        x=values[k].to(Float32)
                        accum[k]=add_rn(accum[k],mul_rn(x,x))
            virtual.append(add_rn(add_rn(add_rn(accum[0],accum[1]),accum[2]),accum[3]))
        combined=add_rn(virtual[0],virtual[1])
        partial[request*256+local_warp*32+lane]=combined
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        rstd=Float32(0)
        if warp<BATCH:
            v0=add_rn(partial[warp*256+lane],partial[warp*256+128+lane])
            v1=add_rn(partial[warp*256+32+lane],partial[warp*256+160+lane])
            v2=add_rn(partial[warp*256+64+lane],partial[warp*256+192+lane])
            v3=add_rn(partial[warp*256+96+lane],partial[warp*256+224+lane])
            ss=add_rn(add_rn(v0,v2),add_rn(v1,v3))
            for i in cutlass.range_constexpr(5):
                ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
            ss=cute.arch.shuffle_sync(ss,0)
            rstd=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/ROW)),Float32(self.dims.eps)))
        return rstd

    @cute.jit
    def norm_dependent_loader(self, ctx, model):
        wait_header(ctx, model.bar)
        for b in cutlass.range_constexpr(BATCH):page_wait(ctx,b,LOADER)
        fence_proxy_async()
        mark(ctx,LOADER_COPY_BEGIN)
        if ctx.lane==0:
            fence_dependency_global()
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_INPUT),BATCH*ROW_BYTES)
            for b in cutlass.range_constexpr(BATCH):
                bulk_g2s(ctx.page_ptr(b,BFloat16),model.hidden[(b,None)].iterator,ROW_BYTES,ctx.sem(MV_INPUT))

    @cute.jit
    def norm_nondependent_loader(self, ctx, model):
        page_wait(ctx,NORM_PAGE,LAUNCHER)
        fence_proxy_async()
        if ctx.lane==0:
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(MV_CONST),ROW_BYTES)
            if ctx.inst(W_CHUNK)==2:
                bulk_g2s(ctx.page_ptr(NORM_PAGE,BFloat16),model.ln_final.iterator,ROW_BYTES,ctx.sem(MV_CONST))
            elif ctx.inst(W_CHUNK)==1:
                bulk_g2s(ctx.page_ptr(NORM_PAGE,BFloat16),weight_ptr(model, ctx.inst(W_LAYER), weight_slots.MLP_NORM),ROW_BYTES,ctx.sem(MV_CONST))
            else:
                bulk_g2s(ctx.page_ptr(NORM_PAGE,BFloat16),weight_ptr(model, ctx.inst(W_LAYER), weight_slots.ATTN_NORM),ROW_BYTES,ctx.sem(MV_CONST))

    @cute.jit
    def norm_consumer(self,ctx,model):
        warp,lane=ctx.warp,ctx.lane
        cute.arch.mbarrier_wait(ctx.sem(MV_INPUT),0)
        mark(ctx,CONSUMER_READY_BASE+warp)
        self.shared_rms_in_place(ctx,model)
        cute.arch.sync_warp()
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:
            for b in cutlass.range_constexpr(BATCH):ctx.finish_page(b,1)
            cute.arch.mbarrier_arrive(ctx.sem(MV_DONE))

    @cute.jit
    def norm_storer(self,ctx,model):
        # Publish first: the machine waits on this signal, while the unused-page
        # handshake only matters to the next instruction on this worker.
        cute.arch.mbarrier_wait(ctx.sem(MV_DONE),0)
        mark(ctx,STORE_BEGIN)
        if ctx.lane==0:signal_tile(ctx,model.bar,0)
        mark(ctx,SIGNAL)
        for lid in cutlass.range_constexpr(NORM_PAGE+1,NUM_PAGES):
            page_wait(ctx,lid,STORER)
            page_release(ctx,lid,STORER)
        mark(ctx,STORE_END)
