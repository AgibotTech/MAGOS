"""RTX4090 experimental five-role attention, GQA2 cp.async: one full-sequence task, 128-key blocks.

K pages 0..3, V pages 4..7, constants 8, produced raw QKV 9, output 10.
K has independent64-key FULL/FREE cohorts of8warps each. V uses all16warps.
All consumers release their K half after QK
and V after PV; the immutable loader overlaps the next bank with current work.
The current K/V row comes from dependent raw QKV and is inserted by consumers.
Scratch: BF16 Q [GQA,128] then FP32 scores [GQA,128], reused as BF16 probabilities
only after all consumers finish reading scores. Two instruction slots remain VM-owned.
"""
from cutlass.cutlass_dsl import dsl_user_op
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32,Int64,Uint32
from Megatemplate.sync import signal_add, wait_header
from Megatemplate.arch.sm89 import cp_async_g2s, cp_async_arrive, mbarrier_arrive, mbarrier_wait
from ..instructions import BATCH,PARTITIONS,W_FINAL_SIGNAL,W_KV_HEAD,W_LAYER,W_REQUEST
from .events import (SEM_INPUT,SEM_WEIGHT,SEM_OUTPUT_READY,SEM_PARTIAL,SEM_ACT,SEM_DONE,
    KV_FULL0,KV_FULL1,KV_FREE0,KV_FREE1,MERGE_DECISION as K_HALF1_FULL,SCORE_READY0 as K_HALF1_FREE,AT_CONST,AT_RAW,AT_RED,LOADER_COPY_BEGIN,LOADER_COPY_END,
    IMMUTABLE_BEGIN,IMMUTABLE_END,STORE_BEGIN,STORE_END,SIGNAL,
    CONSUMER_READY_BASE,CONSUMER_MATH_END_BASE,LOADER,LAUNCHER,STORER,
    mark,page_wait,page_release,consumer_sync)


def round_bf16(x):
    return x.to(Float32).to(BFloat16).to(Float32)


@dsl_user_op
def mul_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mul.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


@dsl_user_op
def reciprocal_rn(x, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "div.rn.f32 {$w0}, 0f3f800000, {$r0};",
        write_only_types=[Float32], read_only_args=[Float32(x)], loc=loc, ip=ip)


@dsl_user_op
def pack_bf16(lo, hi, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};",
        write_only_types=[Uint32], read_only_args=[Float32(lo), Float32(hi)], loc=loc, ip=ip)


@dsl_user_op
def mma_1688(a0, a1, b0, c0, c1, c2, c3, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{{$w0},{$w1},{$w2},{$w3}}, {{$r0},{$r1}}, {{$r2}}, {{$r3},{$r4},{$r5},{$r6}};",
        write_only_types=[Float32] * 4, read_only_args=[a0, a1, b0, c0, c1, c2, c3], loc=loc, ip=ip)



class AttentionRoles:
    def init_attention(self,cfg,dims):
        assert PARTITIONS==1 and dims.head_dim==128 and dims.gqa==2
        assert cfg.consumer_warps==16 and cfg.page_bytes==8192 and cfg.num_pages==11
        assert cfg.scratch_bytes>=4096 and (AT_CONST,AT_RAW,AT_RED)==(8,9,10)

    @cute.jit
    def kv_row(self,cache:cute.Tensor,layer,head,row):
        elem=((Int64(layer)*self.dims.kv_heads+Int64(head))*Int64(cute.size(cache,mode=[2]))+Int64(row))*128
        return cute.make_ptr(BFloat16,cache.iterator.toint()+elem*2,cute.AddressSpace.gmem,assumed_align=16)

    @cute.jit
    def attention_dependent_loader(self,ctx,model):
        d=self.dims;head,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        wait_header(ctx,model.bar)
        page_wait(ctx,AT_RAW,LOADER)
        mark(ctx,LOADER_COPY_BEGIN)
        row=model.qkv_out.iterator+b*d.qkv_dim;raw=ctx.page_ptr(AT_RAW,BFloat16)
        cp_async_g2s(raw,row+head*d.gqa*128,d.gqa*128*2,ctx.lane)
        cp_async_g2s(raw+d.gqa*128,row+d.q_dim+head*128,128*2,ctx.lane)
        cp_async_g2s(raw+(d.gqa+1)*128,row+d.q_dim+d.kv_dim+head*128,128*2,ctx.lane)
        cp_async_arrive(ctx.sem(SEM_INPUT),ctx.lane)
        mbarrier_wait(ctx.sem(SEM_INPUT),0);mark(ctx,LOADER_COPY_END)

    @cute.jit
    def attention_nondependent_loader(self,ctx,model):
        layer,head,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        p=model.pos[b];base=b*(cute.size(model.k_cache,mode=[2])//BATCH)
        for lid in cutlass.range_constexpr(9):page_wait(ctx,lid,LAUNCHER)
        mark(ctx,IMMUTABLE_BEGIN);const=ctx.page_ptr(AT_CONST,BFloat16)
        cp_async_g2s(const,model.q_norm[(layer,None)].iterator,256,ctx.lane)
        cp_async_g2s(const+128,model.k_norm[(layer,None)].iterator,256,ctx.lane)
        cp_async_g2s(const+256,model.rope_cos[(p,None)].iterator,256,ctx.lane)
        cp_async_g2s(const+384,model.rope_sin[(p,None)].iterator,256,ctx.lane)
        cp_async_arrive(ctx.sem(SEM_WEIGHT),ctx.lane)
        for chunk in range((p+127)//128):
            if chunk>0:mbarrier_wait(ctx.sem(KV_FREE0),(chunk-1)&1)
            self.copy_k_half(ctx,model.k_cache,layer,head,base,p,chunk,0)
            cp_async_arrive(ctx.sem(KV_FULL0),ctx.lane)
            if chunk>0:mbarrier_wait(ctx.sem(K_HALF1_FREE),(chunk-1)&1)
            self.copy_k_half(ctx,model.k_cache,layer,head,base,p,chunk,1)
            cp_async_arrive(ctx.sem(K_HALF1_FULL),ctx.lane)
            if chunk>0:mbarrier_wait(ctx.sem(KV_FREE1),(chunk-1)&1)
            self.copy_history_block(ctx,model.v_cache,layer,head,base,p,chunk,4)
            cp_async_arrive(ctx.sem(KV_FULL1),ctx.lane)
        mark(ctx,IMMUTABLE_END)

    @cute.jit
    def copy_valid_page(self,ctx,cache,layer,head,token,count,page:cutlass.Constexpr):
        dst=ctx.page_ptr(page,BFloat16)
        src=self.kv_row(cache,layer,head,token)
        if count==32:
            cp_async_g2s(dst, src, 8192, ctx.lane, hint="128B")
        elif count==16:
            cp_async_g2s(dst, src, 4096, ctx.lane, hint="128B")
        else:
            for pair in range(count//2):
                cp_async_g2s(dst+pair*256,src+pair*256,512,ctx.lane)
            if (count & 1)==1:
                off=(count//2)*256
                cp_async_g2s(dst+off,src+off,256,ctx.lane)

    @cute.jit
    def copy_k_half(self,ctx,cache,layer,head,base,p,chunk,half:cutlass.Constexpr):
        for piece in cutlass.range_constexpr(2):
            first=chunk*128+half*64+piece*32
            count=cute.math.min(Int32(32),p-first)
            if count>0:
                self.copy_valid_page(ctx,cache,layer,head,base+first,count,half*2+piece)

    @cute.jit
    def copy_history_block(self,ctx,cache,layer,head,base,p,chunk,first_page:cutlass.Constexpr):
        for piece in cutlass.range_constexpr(4):
            first=chunk*128+piece*32
            count=cute.math.min(Int32(32),p-first)
            if count>0:
                self.copy_valid_page(ctx,cache,layer,head,base+first,count,first_page+piece)

    @cute.jit
    def attention_consumer(self,ctx,model):
        lane,warp=ctx.lane,ctx.warp
        d=self.dims;layer,kvh,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        p=model.pos[b]
        raw=ctx.page_tensor(AT_RAW,BFloat16,cute.make_layout((self.dims.gqa+2)*128))
        const=ctx.page_tensor(AT_CONST,BFloat16,cute.make_layout(512))
        qb=cute.make_tensor(ctx.scratch_ptr(BFloat16),cute.make_layout(d.gqa*128))
        qu=cute.make_tensor(ctx.scratch_ptr(Uint32),cute.make_layout(d.gqa*64))
        scores=cute.make_tensor(ctx.scratch_ptr(Float32)+d.gqa*64,cute.make_layout(d.gqa*128))
        probs=cute.make_tensor(ctx.scratch_ptr(BFloat16)+d.gqa*128,cute.make_layout(d.gqa*128))
        pu=cute.make_tensor(ctx.scratch_ptr(Uint32)+d.gqa*64,cute.make_layout(d.gqa*64))
        mbarrier_wait(ctx.sem(SEM_INPUT),0)
        mbarrier_wait(ctx.sem(SEM_WEIGHT),0)
        mbarrier_wait(ctx.sem(SEM_OUTPUT_READY),0)
        mark(ctx,CONSUMER_READY_BASE+warp)
        if warp < d.gqa + 1:
            h = warp
            xs=[];ss=Float32(0)
            for i in cutlass.range_constexpr(4):
                x=raw[h*128+lane+32*i].to(Float32);xs.append(x);ss=ss+x*x
            # Per-head FP32 mean: Q sums four stride32 values;
            # K pairs the two stride64 sums before combining them.
            # Both finish with shuffle-down1,2,4,8,16.
            if h==d.gqa:
                ss=(xs[0]*xs[0]+xs[2]*xs[2])+(xs[1]*xs[1]+xs[3]*xs[3])
            for shift in cutlass.range_constexpr(5):
                ss=ss+cute.arch.shuffle_sync_down(ss,1<<shift)
            ss=cute.arch.shuffle_sync(ss,0)
            rr=cute.math.rsqrt(ss/128+d.eps);ns=[]
            for i in cutlass.range_constexpr(4):
                weight=const[(0 if h<d.gqa else 128)+lane+32*i].to(Float32)
                ns.append(round_bf16(weight*round_bf16(xs[i]*rr)))
            for i in cutlass.range_constexpr(4):
                rot=-ns[i+2] if i<2 else ns[i-2]
                co=const[256+lane+32*i].to(Float32);si=const[384+lane+32*i].to(Float32)
                value=(round_bf16(mul_rn(ns[i],co))+round_bf16(mul_rn(rot,si))).to(BFloat16)
                if h<d.gqa:qb[h*128+lane+32*i]=value
                else:raw[self.dims.gqa*128+lane+32*i]=value
            cute.arch.sync_warp()
            if lane==0:mbarrier_arrive(ctx.sem(SEM_ACT))
        mbarrier_wait(ctx.sem(SEM_ACT),0)
        g,t=lane//4,lane%4
        # Each warp owns eight columns for all GQA rows. Unlike the earlier
        # per-head mapping, one PV MMA covers all GQA heads at each K8 step.
        pv0=Float32(0);pv1=Float32(0);pv2=Float32(0);pv3=Float32(0)
        es=cute.make_rmem_tensor((4,),Float32);es.fill(0.0)
        # Final output occupies2*GQA*128 bytes; factors follow that region.
        # Storer owns this entire page and waits for every consumer before reuse.
        factors=ctx.page_tensor(AT_RED,Float32,cute.make_layout(d.gqa*64+2*d.gqa))
        mr=Float32(-float('inf'));denom=Float32(0)
        for chunk in range((p+127)//128):
            if warp<8:mbarrier_wait(ctx.sem(KV_FULL0),chunk&1)
            else:mbarrier_wait(ctx.sem(K_HALF1_FULL),chunk&1)
            # Zero padding, inserting only the dependent current row. No loader writes
            # these rows. Each warp synchronizes its own K rows before the QK read begins.
            if warp==(p-chunk*128)//8:
                for j in cutlass.range_constexpr(8):
                    token=warp*8+j
                    if chunk*128+token>=p:
                        kp=ctx.page_tensor(token//32,BFloat16,cute.make_layout(4096))
                        for i in cutlass.range_constexpr(4):
                            off=lane+32*i;kval=Float32(0)
                            if chunk*128+token==p:
                                kval=raw[self.dims.gqa*128+off].to(Float32)
                            kp[(token%32)*128+off]=kval.to(BFloat16)
            # EveryQKwarp reads only the eight rows written by that samewarp.
            cute.arch.sync_warp()
            kt=warp*8+g
            kp=ctx.page_tensor(kt//32,Uint32,cute.make_layout(2048))
            c0=Float32(0);c1=Float32(0);c2=Float32(0);c3=Float32(0)
            if warp*8<=p-chunk*128:
                for step in cutlass.range_constexpr(16):
                    a0=qu[(g%d.gqa)*64+step*4+t]
                    b0=kp[(kt%32)*64+step*4+t]
                    c0,c1,c2,c3=mma_1688(a0,a0,b0,c0,c1,c2,c3)
            # Last-reader handoff for each64-key cohort; all eight readers count.
            cute.arch.sync_warp()
            if lane==0:
                if warp<8:mbarrier_arrive(ctx.sem(KV_FREE0))
                else:mbarrier_arrive(ctx.sem(K_HALF1_FREE))
            # Scores overlap the previous chunk's BF16 probabilities in scratch.
            # All PV readers must finish before any warp overwrites that storage.
            # K copies/reads may overlap previous PV; scores writes may not.
            consumer_sync(ctx)
            if g<d.gqa:
                s0=mul_rn(mul_rn(c0,d.attn_scale),Float32(1.4426950408889634))
                s1=mul_rn(mul_rn(c1,d.attn_scale),Float32(1.4426950408889634))
                if chunk*128+warp*8+2*t>p:s0=Float32(-float('inf'))
                if chunk*128+warp*8+2*t+1>p:s1=Float32(-float('inf'))
                scores[g*128+warp*8+2*t]=s0;scores[g*128+warp*8+2*t+1]=s1
            # Scores for all128keys must be ready before anysoftmax reads.
            consumer_sync(ctx)
            if warp<d.gqa:
                ss=[];localmax=Float32(-float('inf'))
                for i in cutlass.range_constexpr(4):
                    val=scores[warp*128+lane+32*i];ss.append(val)
                    localmax=cute.math.max(localmax,val)
                mn=cute.math.max(mr,cute.arch.warp_reduction_max(localmax))
                corr=cute.math.exp2(mr-mn)
                for i in cutlass.range_constexpr(4):es[i]=cute.math.exp2(ss[i]-mn)
                total=Float32(0)
                for i in cutlass.range_constexpr(4):total=total+es[i]
                denom=mul_rn(denom,corr)+cute.arch.warp_reduction_sum(total)
                mr=mn
                if lane==0:
                    factors[d.gqa*64+2*warp]=corr;factors[d.gqa*64+1+2*warp]=denom
            # Scores may be overwritten only after all warps have read them.
            consumer_sync(ctx)
            if warp<d.gqa:
                for i in cutlass.range_constexpr(4):probs[warp*128+lane+32*i]=es[i].to(BFloat16)
            consumer_sync(ctx)
            mbarrier_wait(ctx.sem(KV_FULL1),chunk&1)
            # FULL-ready complete history has no local V writes to rendezvous.
            # Tail/current block retains every writer/reader. Cross-iteration
            # probability scratch remains protected BEFORE scores above.
            if (chunk+1)*128>p:
                if warp==(p-chunk*128)//8:
                    for j in cutlass.range_constexpr(8):
                        token=warp*8+j
                        if chunk*128+token>=p:
                            vp=ctx.page_tensor(4+token//32,BFloat16,cute.make_layout(4096))
                            for i in cutlass.range_constexpr(4):
                                off=lane+32*i;vval=Float32(0)
                                if chunk*128+token==p:
                                    vval=raw[(self.dims.gqa+1)*128+off].to(Float32)
                                vp[(token%32)*128+off]=vval.to(BFloat16)
                # Current-row/padding V writes finish before any warp's PV read.
                consumer_sync(ctx)
            if g<d.gqa:
                corr_g=factors[d.gqa*64+2*g]
                pv0=mul_rn(pv0,corr_g);pv1=mul_rn(pv1,corr_g)
            if (chunk+1)*128<=p:
                for step in cutlass.range_constexpr(16):
                    pa=Uint32(0)
                    if g<d.gqa:pa=Uint32(pu[g*64+step*4+t])
                    vtoken=step*8+2*t
                    if cutlass.const_expr(step % 4 == 0):  # Four K8 steps share a 32-token V page.
                        vp = ctx.page_tensor(4 + step // 4, BFloat16, cute.make_layout(4096))
                    dim=warp*8+g
                    vlo=vp[(vtoken%32)*128+dim].to(Float32)
                    vhi=vp[(vtoken%32+1)*128+dim].to(Float32)
                    vb=pack_bf16(vlo,vhi)
                    pv0,pv1,pv2,pv3=mma_1688(pa,Uint32(0),vb,pv0,pv1,pv2,pv3)
            else:
                for step in range((p-chunk*128+8)//8):
                    pa=Uint32(0)
                    if g<d.gqa:pa=Uint32(pu[g*64+step*4+t])
                    vtoken=step*8+2*t
                    vp=ctx.page_tensor(4+vtoken//32,BFloat16,cute.make_layout(4096))
                    dim=warp*8+g
                    vlo=vp[(vtoken%32)*128+dim].to(Float32)
                    vhi=vp[(vtoken%32+1)*128+dim].to(Float32)
                    vb=pack_bf16(vlo,vhi)
                    pv0,pv1,pv2,pv3=mma_1688(pa,Uint32(0),vb,pv0,pv1,pv2,pv3)
            cute.arch.sync_warp()
            if lane==0:mbarrier_arrive(ctx.sem(KV_FREE1))
        output=ctx.page_tensor(AT_RED,BFloat16,cute.make_layout(self.dims.gqa*128))
        if p % 128 == 0:
            # The singleton is the newly rotated key and current value already in AT_RAW.
            # Merge its exact softmax state with the accumulators for whole history blocks.
            if warp < d.gqa:
                dot = Float32(0)
                for j in cutlass.range_constexpr(4):
                    k = raw[d.gqa*128 + j*32 + lane].to(Float32)
                    q = qb[warp*128 + j*32 + lane].to(Float32)
                    dot = cute.math.fma(k,q,dot)
                score = cute.arch.warp_reduction_sum(dot)*Float32(d.attn_scale*1.4426950408889634)
                peak = cute.math.max(mr,score)
                old_factor = cute.math.exp2(mr-peak)
                new_factor = cute.math.exp2(score-peak)
                inv = reciprocal_rn(denom*old_factor+new_factor)
                if lane == 0:
                    factors[d.gqa*64+2*warp]=old_factor*inv
                    factors[d.gqa*64+2*warp+1]=new_factor*inv
            consumer_sync(ctx)
            if g<d.gqa:
                dim=warp*8+2*t
                keep=factors[d.gqa*64+2*g]
                add=factors[d.gqa*64+2*g+1]
                v0=raw[(d.gqa+1)*128+dim].to(Float32)
                v1=raw[(d.gqa+1)*128+dim+1].to(Float32)
                output[g*128+dim]=(pv0*keep+v0*add).to(BFloat16)
                output[g*128+dim+1]=(pv1*keep+v1*add).to(BFloat16)
        elif g<d.gqa:
            inv=reciprocal_rn(factors[d.gqa*64+1+2*g])
            dim=warp*8+2*t
            output[g*128+dim]=mul_rn(pv0,inv).to(BFloat16)
            output[g*128+dim+1]=mul_rn(pv1,inv).to(BFloat16)
        consumer_sync(ctx)
        cute.arch.sync_warp()
        if lane==0:mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def attention_storer(self,ctx,model):
        page_wait(ctx,AT_RED,STORER)
        if ctx.lane==0:mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        mbarrier_wait(ctx.sem(SEM_PARTIAL),0)
        mbarrier_wait(ctx.sem(SEM_DONE),0);mark(ctx,STORE_BEGIN)
        layer,head,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        raw=ctx.page_tensor(AT_RAW,BFloat16,cute.make_layout((self.dims.gqa+2)*128))
        output=ctx.page_tensor(AT_RED,BFloat16,cute.make_layout(self.dims.gqa*128))
        for i in cutlass.range_constexpr(self.dims.gqa*4):
            off=ctx.lane+32*i;model.attn_out[(b,head*self.dims.gqa*128+off)]=output[off]
        row=b*(cute.size(model.k_cache,mode=[2])//BATCH)+model.pos[b]
        kr=cute.make_tensor(self.kv_row(model.k_cache,layer,head,row),cute.make_layout(128))
        vr=cute.make_tensor(self.kv_row(model.v_cache,layer,head,row),cute.make_layout(128))
        for i in cutlass.range_constexpr(4):
            off=ctx.lane+32*i;kr[off]=raw[self.dims.gqa*128+off];vr[off]=raw[(self.dims.gqa+1)*128+off]
        cute.arch.sync_warp()
        if ctx.lane==0:
            signal_add(model.bar,ctx.inst(W_FINAL_SIGNAL))
        mark(ctx,SIGNAL);mark(ctx,STORE_END)
        for lid in cutlass.range_constexpr(11):page_release(ctx,lid,STORER)
