"""Two history partitions per (request, KV head), double-buffered in pages 0–7.

Page 8 holds current Q/gate/K/V and page 9 holds normalized queries. The
producer copies 16 adjacent K/V pairs per page and can issue the second
history bank while consumers wait on the first.
Bank reuse waits for all 16 reader warps. The last partition merges the FP32
splits in ascending order and publishes the head.
"""
from ...primitives import add_rn, fma_rn, load_b_trans, load_partial_cg, log_approx, mma_16816, mul_rn, reciprocal_rn, round_bf, weight_ptr
import struct
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32,Int64,Uint32
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import wait_header, signal_add, arrive_last
from ..instructions import KV_PAIR_PITCH, KV_PAGE_TOKENS, NUM_PAGES,BATCH,PARTITIONS,W_FINAL_SIGNAL,W_KV_HEAD,W_LAYER,W_REQUEST,W_PARTITION
from ..flash_policy import MAX_KV_BLOCKS
from .events import (SEM_INPUT,SEM_WEIGHT,SEM_OUTPUT_READY,SEM_NORM,SEM_DONE,SEM_PARTIAL,MERGE_DECISION,
    KV_FULL0,KV_FREE0,LOADER_COPY_BEGIN,LOADER_COPY_END,IMMUTABLE_BEGIN,
    IMMUTABLE_END,STORE_BEGIN,STORE_END,SIGNAL,CONSUMER_READY_BASE,
    CONSUMER_MATH_END_BASE,LOADER,LAUNCHER,STORER,mark,page_wait,page_release,kv_mark)

KV_TOKENS = KV_PAGE_TOKENS
KV_PITCH = KV_PAIR_PITCH
Q_PITCH=264
P_PITCH=72
RAW,CONST,QPAGE=8,9,9

@cute.jit
def consumer_sync(ctx):
    cute.arch.barrier(barrier_id=1,number_of_threads=32*ctx.cfg.consumer_warps)

class AttentionRoles:
    def init_attention(self):
        d,c=self.dims,self.cfg
        self.flash_scale_log2=struct.unpack('f',struct.pack('f',d.attn_scale))[0]*1.4426950408889634
        assert PARTITIONS==2 and d.head_dim==256 and d.gqa==6 and d.rotary_dim==64
        assert d.heads==24 and d.kv_heads==4 and c.num_pages==NUM_PAGES
        assert KV_TOKENS*KV_PITCH*2 <= c.page_bytes
        assert 6*Q_PITCH*2 <= c.page_bytes
        assert 2048+6*P_PITCH*2 <= 3072
        assert 4096+1280 < c.scratch_bytes-4
        assert NUM_PAGES >= 10
        assert c.consumer_warps==16 and c.scratch_bytes>=6*128*4
        assert MAX_KV_BLOCKS == 129

    @cute.jit
    def split_width(self, blocks):
        width=Int32(1)
        if blocks>66:
            width=cute.math.min(Int32(64),(blocks+1)//2)
        return width

    @cute.jit
    def kv_lid(self,bank,piece):
        # Four 16-token pages hold the K/V pairs for each 64-token bank.
        return piece+bank*4

    @cute.jit
    def kv_row(self,cache,request,slot,head,token):
        elem=(((Int64(slot)*BATCH+Int64(request))*self.dims.kv_heads+Int64(head))*Int64(cute.size(cache,mode=[3]))+Int64(token))*KV_PITCH
        return cute.make_ptr(BFloat16,cache.iterator.toint()+elem*2,cute.AddressSpace.gmem,assumed_align=16)

    @cute.jit
    def load_current_qkv(self,ctx,model):
        d=self.dims;head,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        wait_header(ctx,model.bar)
        page_wait(ctx,RAW,LOADER)
        fence_proxy_async();cute.arch.sync_warp()
        if ctx.lane==0:
            fence_dependency_global();mark(ctx,LOADER_COPY_BEGIN)
            row=model.qkv_out[(b,None)].iterator;raw=ctx.page_ptr(RAW,BFloat16)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT),14*256*2)
            bulk_g2s(raw,row+head*12*256,12*256*2,ctx.sem(SEM_INPUT))
            bulk_g2s(raw+12*256,row+d.q_gate_dim+head*256,512,ctx.sem(SEM_INPUT))
            bulk_g2s(raw+13*256,row+d.q_gate_dim+d.kv_dim+head*256,512,ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT),0);mark(ctx,LOADER_COPY_END)

    @cute.jit
    def split_partial_dependent_loader(self,ctx,model):
        self.load_current_qkv(ctx,model)

    @cute.jit
    def split_partial_nondependent_loader(self,ctx,model):
        slot=self.full_slot(ctx.inst(W_LAYER));head,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        p=model.pos[b]
        for lid in cutlass.range_constexpr(10):
            if cutlass.const_expr(lid!=RAW and lid!=QPAGE):page_wait(ctx,lid,LAUNCHER)
        fence_proxy_async();cute.arch.sync_warp()
        if ctx.lane==0:
            mark(ctx,IMMUTABLE_BEGIN);const=ctx.scratch_ptr(BFloat16)+2048
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT),1280)
            bulk_g2s(const,weight_ptr(model, ctx.inst(W_LAYER), weight_slots.Q_NORM),512,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+256,weight_ptr(model, ctx.inst(W_LAYER), weight_slots.K_NORM),512,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+512,model.rope_cos[(p,None)].iterator,128,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+576,model.rope_sin[(p,None)].iterator,128,ctx.sem(SEM_WEIGHT))
        blocks=(p+64)//64
        width=self.split_width(blocks);splits=(blocks+width-1)//width
        first=(splits*ctx.inst(W_PARTITION)//PARTITIONS)*width
        last=cute.math.min(blocks,(splits*(ctx.inst(W_PARTITION)+1)//PARTITIONS)*width)
        for localturn in range(last-first):
            turn=first+localturn
            bank=localturn%2
            split=turn//width
            chunk=cute.math.min((split+1)*width,blocks)-1-turn%width
            kv_mark(ctx,localturn,0)
            if localturn>=2:cute.arch.mbarrier_wait(ctx.sem(KV_FREE0+bank),((localturn//2)-1)&1)
            kv_mark(ctx,localturn,1)
            n=cute.math.min(Int32(64),p-chunk*64)
            fence_proxy_async();cute.arch.sync_warp()
            if ctx.lane==0:
                kv_mark(ctx,localturn,2)
                if n==0:
                    cute.arch.mbarrier_arrive(ctx.sem(KV_FULL0+bank))
                else:
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(KV_FULL0+bank),n*KV_PITCH*2)
            cute.arch.sync_warp()
            piece = ctx.lane
            count = cute.math.min(Int32(KV_TOKENS), n - piece * KV_TOKENS)
            if piece < 4 and count > 0:
                token = chunk * 64 + piece * KV_TOKENS
                bulk_g2s(ctx.page_ptr(self.kv_lid(bank,piece),BFloat16),
                                self.kv_row(model.k_cache,b,slot,head,token),
                                count*KV_PITCH*2,ctx.sem(KV_FULL0+bank),cache_policy="evict_first")
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT),0);mark(ctx,IMMUTABLE_END)

    @cute.jit
    def qk_norm_rope(self,ctx,raw,qb,const):
        lane,warp=ctx.lane,ctx.warp
        for h in cutlass.range_constexpr(7):
            if warp==h:
                base=2*h*256 if h<6 else 12*256
                sums=[]
                # Actual Torch Reduce.cuh vector4 input path: Q24 uses32x16,
                # K4 uses64x4. Keep its distinct local and half-tree order.
                if cutlass.const_expr(h<6):
                    for j in cutlass.range_constexpr(4):
                        x=raw[base+4*lane+j].to(Float32);y=raw[base+4*lane+j+128].to(Float32)
                        sums.append(add_rn(mul_rn(x,x),mul_rn(y,y)))
                    ss=add_rn(add_rn(add_rn(sums[0],sums[1]),sums[2]),sums[3])
                else:
                    for v in cutlass.range_constexpr(2):
                        s=Float32(0)
                        for j in cutlass.range_constexpr(4):
                            x=raw[base+4*(lane+32*v)+j].to(Float32)
                            s=add_rn(s,mul_rn(x,x))
                        sums.append(s)
                    ss=add_rn(sums[0],sums[1])
                for i in cutlass.range_constexpr(5):ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
                ss=cute.arch.shuffle_sync(ss,0)
                rr=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/256)),Float32(self.dims.eps)))
                ns=[]
                for i in cutlass.range_constexpr(8):
                    dim=lane+32*i;x=raw[base+dim].to(Float32);weight=const[(0 if h<6 else 256)+dim].to(Float32)
                    ns.append(round_bf(mul_rn(mul_rn(x,rr),add_rn(Float32(1),weight))))
                for i in cutlass.range_constexpr(8):
                    dim=lane+32*i;value=ns[i]
                    if cutlass.const_expr(i<2):
                        rot=-ns[1] if i==0 else ns[0]
                        co=const[512+dim].to(Float32);si=const[576+dim].to(Float32)
                        value=round_bf(add_rn(round_bf(mul_rn(value,co)),round_bf(mul_rn(rot,si))))
                    if cutlass.const_expr(h<6):qb[h*Q_PITCH+dim]=value.to(BFloat16)
                    else:raw[12*256+dim]=value.to(BFloat16)
                cute.arch.sync_warp()
                if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_NORM))

    @cute.jit
    def split_partial_consumer(self,ctx,model):
        lane,warp=ctx.lane,ctx.warp;kvh,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST);p=model.pos[b]
        raw=ctx.page_tensor(RAW,BFloat16,cute.make_layout(3584));const=cute.make_tensor(ctx.scratch_ptr(BFloat16)+2048,cute.make_layout(640))
        qb=ctx.page_tensor(QPAGE,BFloat16,cute.make_layout(6*Q_PITCH));qu=ctx.page_tensor(QPAGE,Uint32,cute.make_layout(3*Q_PITCH))
        scores=cute.make_tensor(ctx.scratch_ptr(Float32),cute.make_layout(384))
        probs=cute.make_tensor(ctx.scratch_ptr(BFloat16)+1024,cute.make_layout(6*P_PITCH))
        pu=cute.make_tensor(ctx.scratch_ptr(Uint32)+512,cute.make_layout(3*P_PITCH))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT),0);cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT),0);cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY),0)
        mark(ctx,CONSUMER_READY_BASE+warp)
        self.qk_norm_rope(ctx,raw,qb,const);cute.arch.mbarrier_wait(ctx.sem(SEM_NORM),0)
        head=warp;g,t=lane//4,lane%4
        acc=cute.make_rmem_tensor((2,4),Float32);acc.fill(0.0)
        corrections=cute.make_tensor(ctx.scratch_ptr(Float32)+768,cute.make_layout(6))
        inverses=cute.make_tensor(ctx.scratch_ptr(Float32)+776,cute.make_layout(6))
        mr=Float32(-float('inf'));denom=Float32(0);scale=Float32(self.flash_scale_log2)
        blocks=(p+64)//64
        width=self.split_width(blocks);splits=(blocks+width-1)//width
        first=(splits*ctx.inst(W_PARTITION)//PARTITIONS)*width
        last=cute.math.min(blocks,(splits*(ctx.inst(W_PARTITION)+1)//PARTITIONS)*width)
        for localturn in range(last-first):
            turn=first+localturn
            bank=localturn%2
            split=turn//width
            chunk=cute.math.min((split+1)*width,blocks)-1-turn%width
            if turn%width==0:
                acc.fill(0.0);mr=Float32(-float('inf'));denom=Float32(0)
            if warp==0:kv_mark(ctx,localturn,4)
            cute.arch.mbarrier_wait(ctx.sem(KV_FULL0+bank),(localturn//2)&1)
            if warp==0:kv_mark(ctx,localturn,5)
            if chunk*64==p and turn==split*width and turn+1==blocks:
                # A split with only the current token has probability exactly one.
                # Compute its QK score with the same MMA instruction and K order.
                if warp==0:
                    current=cute.make_tensor(ctx.page_ptr(RAW,Uint32)+1536,cute.make_layout(128))
                    c0,c1,c2,c3=Float32(0),Float32(0),Float32(0),Float32(0)
                    for step in cutlass.range_constexpr(16):
                        ai=(g%6)*(Q_PITCH//2)+step*8+t
                        a0=qu[ai];a2=qu[ai+4]
                        b0=current[step*8+t];b1=current[step*8+t+4]
                        c0,c1,c2,c3=mma_16816(a0,a0,a2,a2,b0,b1,c0,c1,c2,c3)
                    if g<6 and t==0:
                        model.attn_partial[(b,self.full_slot(ctx.inst(W_LAYER)),kvh,split,1536+g)]=mul_rn(c0,Float32(self.dims.attn_scale))
                for segment in cutlass.range_constexpr(3):
                    element=segment*512+warp*32+lane
                    model.attn_partial[(b,self.full_slot(ctx.inst(W_LAYER)),kvh,split,element)]=raw[3328+element%256].to(Float32)
            else:
                if chunk*64+63>=p:
                    for j in cutlass.range_constexpr(4):
                        token=warp*4+j
                        if chunk*64+token>=p:
                            pair=ctx.page_tensor(self.kv_lid(bank,token//16),BFloat16,cute.make_layout(16*KV_PITCH))
                            for i in cutlass.range_constexpr(8):
                                off=lane+32*i;kval=Float32(0);vval=Float32(0)
                                if chunk*64+token==p:kval=raw[3072+off].to(Float32);vval=raw[3328+off].to(Float32)
                                pair[(token%16)*KV_PITCH+off]=kval.to(BFloat16)
                                pair[(token%16)*KV_PITCH+256+off]=vval.to(BFloat16)
                    consumer_sync(ctx)
                if warp<8:
                    kt=warp*8+g;kp=ctx.page_tensor(self.kv_lid(bank,kt//16),Uint32,cute.make_layout(8*KV_PITCH))
                    c0=Float32(0);c1=Float32(0);c2=Float32(0);c3=Float32(0)
                    for step in cutlass.range_constexpr(16):
                        ai=(g%6)*(Q_PITCH//2)+step*8+t;bi=(kt%16)*(KV_PITCH//2)+step*8+t
                        a0=qu[ai];a2=qu[ai+4];b0=kp[bi];b1=kp[bi+4]
                        c0,c1,c2,c3=mma_16816(a0,a0,a2,a2,b0,b1,c0,c1,c2,c3)
                    if g<6:
                        if chunk*64+warp*8+2*t>p:c0=Float32(-float('inf'))
                        if chunk*64+warp*8+2*t+1>p:c1=Float32(-float('inf'))
                        scores[g*64+warp*8+2*t]=c0;scores[g*64+warp*8+2*t+1]=c1
                consumer_sync(ctx)
                if warp<6:
                    ss=[];localmax=Float32(-float('inf'))
                    for i in cutlass.range_constexpr(2):
                        val=scores[head*64+lane+32*i];ss.append(val);localmax=cute.math.max(localmax,val)
                    mn=cute.math.max(mr,cute.arch.warp_reduction_max(localmax));corr=cute.math.exp2(mul_rn(mr-mn,scale));es=[]
                    for i in cutlass.range_constexpr(2):es.append(cute.math.exp2(mul_rn(ss[i],scale)-mul_rn(mn,scale)))
                    denom=mul_rn(denom,corr)
                    for j in cutlass.range_constexpr(8):
                        lo=cute.arch.shuffle_sync(es[j//4],2*t+8*(j%4));hi=cute.arch.shuffle_sync(es[j//4],2*t+8*(j%4)+1)
                        denom=add_rn(denom,lo);denom=add_rn(denom,hi)
                    for i in cutlass.range_constexpr(2):probs[head*P_PITCH+lane+32*i]=es[i].to(BFloat16)
                    if lane==0:corrections[head]=corr
                    mr=mn
                    if turn%width==width-1 or turn==blocks-1:
                        ds=add_rn(denom,cute.arch.shuffle_sync_bfly(denom,offset=2))
                        ds=add_rn(ds,cute.arch.shuffle_sync_bfly(ds,offset=1))
                        inv=reciprocal_rn(ds)
                        if lane==0:
                            inverses[head]=inv
                            model.attn_partial[(b,self.full_slot(ctx.inst(W_LAYER)),kvh,split,1536+head)]=add_rn(mul_rn(mr,Float32(self.dims.attn_scale)),log_approx(ds))
                consumer_sync(ctx)
                # Each warp owns16 output dimensions of all6 query heads.
                # Lane group g supplies the MMA M row; inactive rows6/7 are zero.
                if g<6:
                    for j in cutlass.range_constexpr(2):
                        for z in cutlass.range_constexpr(4):acc[j,z]=mul_rn(acc[j,z],corrections[g])
                for step in cutlass.range_constexpr(4):
                    pa0,pa2=Uint32(0),Uint32(0)
                    if g<6:
                        ai=g*(P_PITCH//2)+step*8+t;pa0=Uint32(pu[ai]);pa2=Uint32(pu[ai+4])
                    vtoken=step*16+2*t
                    vp=ctx.page_tensor(self.kv_lid(bank,vtoken//16),BFloat16,cute.make_layout(16*KV_PITCH))
                    for j in cutlass.range_constexpr(2):
                        dim=warp*16+j*8+g
                        vp_matrix=vp.iterator+(lane%16)*KV_PITCH+256+warp*16+j*8
                        vb0,vb1=load_b_trans(vp_matrix)
                        z0,z1,z2,z3=mma_16816(pa0,pa0,pa2,pa2,vb0,vb1,acc[j,0],acc[j,1],acc[j,2],acc[j,3])
                        acc[j,0]=z0;acc[j,1]=z1;acc[j,2]=z2;acc[j,3]=z3
                if turn%width==width-1 or turn==blocks-1:
                    if g<6:
                        for j in cutlass.range_constexpr(2):
                            dim=warp*16+j*8+2*t
                            for z in cutlass.range_constexpr(2):
                                model.attn_partial[(b,self.full_slot(ctx.inst(W_LAYER)),kvh,split,g*256+dim+z)]=mul_rn(acc[j,z],inverses[g])
            consumer_sync(ctx)
            if warp==0:kv_mark(ctx,localturn,6)
            if lane==0:cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0+bank))
        consumer_sync(ctx)
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        cute.arch.mbarrier_wait(ctx.sem(MERGE_DECISION),0)
        # Storer's acq_rel last-arrival observes all earlier task writes;
        # its shared flag/mbarrier transfers that acquire to every consumer.
        # Direct GMEM merge loads below use .cg; no async TMA proxy is involved.
        flag=cute.make_tensor(ctx.scratch_ptr(Int32)+ctx.cfg.scratch_bytes//4-1,cute.make_layout(1))
        # Flash combine: FP32 normalized split outputs and LSE, no BF16
        # partial round. LSE uses up to4 values/lane then descending XOR tree;
        # output accumulates split0..N-1 with FMA, as the installed CUDA source.
        if flag[0]!=0:
            if warp<6:
                h=warp;slot=self.full_slot(ctx.inst(W_LAYER))
                scales=cute.make_tensor(ctx.scratch_ptr(Float32),cute.make_layout(6*128))
                vals=[];mx=Float32(-float('inf'))
                for i in cutlass.range_constexpr(4):
                    idx=lane+32*i;v=Float32(-float('inf'))
                    if idx<splits:v=load_partial_cg((model.attn_partial[(b,slot,kvh,idx,None)].iterator+1536+h).toint())
                    vals.append(v);mx=cute.math.max(mx,v)
                mx=cute.arch.warp_reduction_max(mx);ss=Float32(0)
                for i in cutlass.range_constexpr(4):ss=add_rn(ss,cute.math.exp(vals[i]-mx))
                for i in cutlass.range_constexpr(5):ss=add_rn(ss,cute.arch.shuffle_sync_bfly(ss,offset=16>>i))
                logsum=add_rn(cute.math.log(ss),mx)
                for i in cutlass.range_constexpr(4):
                    idx=lane+32*i
                    if idx<splits:
                        scale=Float32(1)
                        if splits>1:scale=cute.math.exp(vals[i]-logsum)
                        scales[h*128+idx]=scale
                cute.arch.sync_warp()
                for i in cutlass.range_constexpr(2):
                    dim=lane+128*i
                    value0=Float32(0)
                    value1=Float32(0)
                    value2=Float32(0)
                    value3=Float32(0)
                    for split in range(splits):
                        factor=scales[h*128+split]
                        source=model.attn_partial[(b,slot,kvh,split,None)].iterator+h*256+dim
                        value0=fma_rn(factor,load_partial_cg((source+0).toint()),value0)
                        value1=fma_rn(factor,load_partial_cg((source+32).toint()),value1)
                        value2=fma_rn(factor,load_partial_cg((source+64).toint()),value2)
                        value3=fma_rn(factor,load_partial_cg((source+96).toint()),value3)
                    gate0=raw[(2*h+1)*256+dim+0].to(Float32)
                    sig0=round_bf(Float32(1)/(Float32(1)+cute.math.exp(-gate0)))
                    model.attn_out[(((kvh*6+h)*256+dim+0)//8,b,dim%8)]=round_bf(mul_rn(round_bf(value0),sig0)).to(BFloat16)
                    gate1=raw[(2*h+1)*256+dim+32].to(Float32)
                    sig1=round_bf(Float32(1)/(Float32(1)+cute.math.exp(-gate1)))
                    model.attn_out[(((kvh*6+h)*256+dim+32)//8,b,dim%8)]=round_bf(mul_rn(round_bf(value1),sig1)).to(BFloat16)
                    gate2=raw[(2*h+1)*256+dim+64].to(Float32)
                    sig2=round_bf(Float32(1)/(Float32(1)+cute.math.exp(-gate2)))
                    model.attn_out[(((kvh*6+h)*256+dim+64)//8,b,dim%8)]=round_bf(mul_rn(round_bf(value2),sig2)).to(BFloat16)
                    gate3=raw[(2*h+1)*256+dim+96].to(Float32)
                    sig3=round_bf(Float32(1)/(Float32(1)+cute.math.exp(-gate3)))
                    model.attn_out[(((kvh*6+h)*256+dim+96)//8,b,dim%8)]=round_bf(mul_rn(round_bf(value3),sig3)).to(BFloat16)
        consumer_sync(ctx);mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def split_partial_storer(self,ctx,model):
        for lid in cutlass.range_constexpr(10,NUM_PAGES):page_wait(ctx,lid,STORER);page_release(ctx,lid,STORER)
        page_wait(ctx,QPAGE,STORER)
        if ctx.lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL),0);mark(ctx,STORE_BEGIN)
        raw=ctx.page_tensor(RAW,BFloat16,cute.make_layout(3584))
        slot=self.full_slot(ctx.inst(W_LAYER));head,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST);p=model.pos[b]
        if ctx.inst(W_PARTITION)==0:
            kr=cute.make_tensor(self.kv_row(model.k_cache,b,slot,head,p),cute.make_layout(256));vr=cute.make_tensor(self.kv_row(model.v_cache,b,slot,head,p),cute.make_layout(256))
            for i in cutlass.range_constexpr(8):
                off=ctx.lane+32*i;kr[off]=raw[3072+off];vr[off]=raw[3328+off]
        cute.arch.sync_warp()
        flag=cute.make_tensor(ctx.scratch_ptr(Int32)+ctx.cfg.scratch_bytes//4-1,cute.make_layout(1))
        if ctx.lane==0:
            winner=arrive_last(model.bar,ctx.inst(W_SIG_BASE),PARTITIONS)
            flag[0]=winner
            ctx.record_value(124,winner)
            cute.arch.mbarrier_arrive(ctx.sem(MERGE_DECISION))
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE),0)
        if ctx.lane==0:
            if flag[0]!=0:signal_add(model.bar,ctx.inst(W_FINAL_SIGNAL))
            mark(ctx,SIGNAL)
        mark(ctx,STORE_END)
        for lid in cutlass.range_constexpr(10):page_release(ctx,lid,STORER)
