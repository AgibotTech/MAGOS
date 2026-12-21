"""Grouped-query decode attention with reverse 64-token blocks.

Each task computes a KV partition for one request and one KV head.
The newest partition writes the current KV row. The last arriving task
merges all partial outputs using the partition maxima and denominators.
"""
import struct

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import dsl_user_op
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.instruction import W_SIG_BASE
from Megatemplate.sync import wait_header,signal_add,arrive_last
from ..instructions import BATCH,PARTITIONS,ATTN_QUERY_GROUPS,W_PARTITION,W_FINAL_SIGNAL,W_KV_HEAD,W_LAYER,W_REQUEST
from .events import (SEM_INPUT,SEM_WEIGHT,SEM_OUTPUT_READY,SEM_PARTIAL,SEM_ACT,SEM_DONE,
    KV_FULL0,KV_FREE0,AT_CONST,AT_RAW,AT_RED,LOADER_COPY_BEGIN,LOADER_COPY_END,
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
def add_rn(a, b, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "add.rn.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Float32], read_only_args=[Float32(a), Float32(b)], loc=loc, ip=ip)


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



@dsl_user_op
def load_b_trans(ptr, *, loc=None, ip=None):
    return cute.arch.inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{$w0},{$w1}},[{$r0}];",
        write_only_types=[Uint32] * 2, read_only_args=[ptr.toint()], loc=loc, ip=ip)


@dsl_user_op
def load_partial_vector(ptr, width, *, loc=None, ip=None):
    outputs = ",".join("{$w%d}" % i for i in range(width))
    return cute.arch.inline_ptx(
        f"ld.global.cg.v{width}.f32 {{{outputs}}}, [{{$r0}}];",
        write_only_types=[Float32] * width, read_only_args=[ptr.toint()], loc=loc, ip=ip)


@cute.jit
def softmax_exp2(x):
    # Native scalar exp2. Subnormal probabilities round away in the BF16 PV input.
    return cute.math.exp2(x, approx=True, ftz=True)


class AttentionRoles:
    def init_attention(self,cfg,dims):
        self.flash_scale_log2=struct.unpack("f",struct.pack("f",dims.attn_scale))[0]*1.4426950408889634
        assert PARTITIONS in (2,4) and ATTN_QUERY_GROUPS==1 and dims.head_dim==128 and dims.gqa==4 and dims.heads==32 and dims.kv_heads==8
        assert cfg.consumer_warps==16 and cfg.page_bytes==8192 and cfg.num_pages==11
        assert cfg.scratch_bytes>=3072 and (AT_CONST,AT_RAW,AT_RED)==(8,9,10)

    @cute.jit
    def kv_row(self,cache:cute.Tensor,layer,head,row):
        elem=((Int64(layer)*self.dims.kv_heads+Int64(head))*Int64(cute.size(cache,mode=[2]))+Int64(row))*128
        return cute.make_ptr(BFloat16,cache.iterator.toint()+elem*2,cute.AddressSpace.gmem,assumed_align=16)

    @cute.jit
    def attention_dependent_loader(self,ctx,model):
        d=self.dims;head,b=ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        wait_header(ctx,model.bar)
        page_wait(ctx,AT_RAW,LOADER)
        fence_proxy_async();cute.arch.sync_warp()
        if ctx.lane==0:
            fence_dependency_global();mark(ctx,LOADER_COPY_BEGIN)
            row=model.qkv_out.iterator+b*d.qkv_dim;raw=ctx.page_ptr(AT_RAW,BFloat16)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_INPUT),6*128*2)
            bulk_g2s(raw,row+head*4*128,4*128*2,ctx.sem(SEM_INPUT))
            bulk_g2s(raw+4*128,row+d.q_dim+head*128,128*2,ctx.sem(SEM_INPUT))
            bulk_g2s(raw+5*128,row+d.q_dim+d.kv_dim+head*128,128*2,ctx.sem(SEM_INPUT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT),0);mark(ctx,LOADER_COPY_END)

    @cute.jit
    def attention_nondependent_loader(self,ctx,model):
        kv_base = ctx.page_ptr(0, BFloat16)
        layer,head,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        p=model.pos[b];base=b*(cute.size(model.k_cache,mode=[2])//BATCH)
        for lid in cutlass.range_constexpr(9):page_wait(ctx,lid,LAUNCHER)
        fence_proxy_async();cute.arch.sync_warp()
        if ctx.lane==0:
            mark(ctx,IMMUTABLE_BEGIN);const=ctx.page_ptr(AT_CONST,BFloat16)
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(SEM_WEIGHT),4*128*2)
            bulk_g2s(const,model.q_norm[(layer,None)].iterator,256,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+128,model.k_norm[(layer,None)].iterator,256,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+256,model.rope_cos[(p,None)].iterator,256,ctx.sem(SEM_WEIGHT))
            bulk_g2s(const+384,model.rope_sin[(p,None)].iterator,256,ctx.sem(SEM_WEIGHT))
        blocks=(p+1+63)//64
        part = ctx.inst(W_PARTITION)
        # Balance complete history supertiles. Partition zero also owns the
        # current token, even when it starts a one-token final block.
        start = ((blocks - 1) * (PARTITIONS - part - 1) // (PARTITIONS * 2)) * 2
        end = blocks
        if part > 0:
            end = ((blocks - 1) * (PARTITIONS - part) // (PARTITIONS * 2)) * 2
        # Both K and V use the same transaction barrier. Each DMA lane
        # retains its history base across the full sequence of transfers.
        src = self.kv_row(model.k_cache, layer, head, base)
        page = Int32(0)
        if ctx.lane == 1:
            src = self.kv_row(model.v_cache, layer, head, base)
            page = Int32(4)
        for turn in range(end - start):
            chunk, bank, cycle = end - 1 - turn, turn & 1, turn // 2
            if turn > 1:
                cute.arch.mbarrier_wait(ctx.sem(KV_FREE0 + bank), (cycle - 1) & 1)
            count = Int32(64)
            if turn == 0 and part == 0:
                count = p % 64
            fence_proxy_async()
            if ctx.lane == 0:
                if count > 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(KV_FULL0 + bank), count * 512)
                else:
                    cute.arch.mbarrier_arrive(ctx.sem(KV_FULL0 + bank))
            cute.arch.sync_warp()
            if ctx.lane < 2 and count > 0:
                bulk_g2s(kv_base + (page + 2 * bank) * 4096, src + chunk * 8192,
                         count * 256, ctx.sem(KV_FULL0 + bank), cache_policy="evict_first")
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT),0);mark(ctx,IMMUTABLE_END)

    @cute.jit
    def attention_consumer(self,ctx,model):
        # Pages 0..7 are contiguous and pinned for the lifetime of this slot.
        kv_base = ctx.page_ptr(0, BFloat16)
        kv_words = ctx.page_ptr(0, Uint32)
        lane,warp=ctx.lane,ctx.warp
        d=self.dims;layer,kvh,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
        p=model.pos[b]
        raw=ctx.page_tensor(AT_RAW,BFloat16,cute.make_layout(768))
        const=ctx.page_tensor(AT_CONST,BFloat16,cute.make_layout(512))
        qb=cute.make_tensor(ctx.scratch_ptr(BFloat16),cute.make_layout(512))
        qu=cute.make_tensor(ctx.scratch_ptr(Uint32),cute.make_layout(256))
        cute.arch.mbarrier_wait(ctx.sem(SEM_INPUT),0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_WEIGHT),0)
        cute.arch.mbarrier_wait(ctx.sem(SEM_OUTPUT_READY),0)
        mark(ctx,CONSUMER_READY_BASE+warp)
        if warp < 5:
            h = warp
            # Actual single-token HF q_norm has32 output rows ->32 x16
            # threads; k_norm has8 rows ->64 x8 threads. H=128 does NOT
            # select Reduce.cuh's vectorized-input path (requires H>128).
            xs=[]
            for i in cutlass.range_constexpr(4):
                xs.append(raw[h*128+lane+32*i].to(Float32))
            ss=Float32(0)
            if h<4:
                for i in cutlass.range_constexpr(4):ss=add_rn(ss,mul_rn(xs[i],xs[i]))
            else:
                ss=add_rn(add_rn(mul_rn(xs[0],xs[0]),mul_rn(xs[2],xs[2])),
                          add_rn(mul_rn(xs[1],xs[1]),mul_rn(xs[3],xs[3])))
            for i in cutlass.range_constexpr(5):
                ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
            ss=cute.arch.shuffle_sync(ss,0)
            rr=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/128)),Float32(d.eps)));ns=[]
            for i in cutlass.range_constexpr(4):
                weight=const[(0 if h<4 else 128)+lane+32*i].to(Float32)
                ns.append(round_bf16(weight*round_bf16(xs[i]*rr)))
            for i in cutlass.range_constexpr(4):
                rot=-ns[i+2] if i<2 else ns[i-2]
                co=const[256+lane+32*i].to(Float32);si=const[384+lane+32*i].to(Float32)
                value=(round_bf16(mul_rn(ns[i],co))+round_bf16(mul_rn(rot,si))).to(BFloat16)
                if h<4:qb[h*128+lane+32*i]=value
                else:raw[512+lane+32*i]=value
            cute.arch.sync_warp()
            if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_ACT))
        cute.arch.mbarrier_wait(ctx.sem(SEM_ACT),0)
        head=warp%4
        g,t=lane//4,lane%4
        acc=cute.make_rmem_tensor((4,),Float32);acc.fill(0.0)
        mr=Float32(-float('inf'));denom=Float32(0)
        scale=Float32(self.flash_scale_log2)
        blocks=(p+1+63)//64
        part = ctx.inst(W_PARTITION)
        # Balance complete history supertiles. Partition zero also owns the
        # current token, even when it starts a one-token final block.
        start = ((blocks - 1) * (PARTITIONS - part - 1) // (PARTITIONS * 2)) * 2
        end = blocks
        if part > 0:
            end = ((blocks - 1) * (PARTITIONS - part) // (PARTITIONS * 2)) * 2
        for turn in range(end - start):
            chunk = end - 1 - turn
            bank=turn&1
            cycle=turn//2
            cute.arch.mbarrier_wait(ctx.sem(KV_FULL0+bank),cycle&1)
            # A bank is reused only after all consumers have returned its KV pages.
            scores = cute.make_tensor(ctx.scratch_ptr(Float32) + 256,
                                      cute.make_layout(256))
            if turn == 0 and part == 0 and p % 64 == 0:
                # The last block consists solely of the current token. Its
                # local probability is exactly one and its numerator is V.
                if warp == 0:
                    ku = ctx.page_tensor(AT_RAW, Uint32, cute.make_layout(384))
                    c0,c1,c2,c3=Float32(0),Float32(0),Float32(0),Float32(0)
                    for step in cutlass.range_constexpr(8):
                        ai=(g%4)*64+step*8+t
                        bi=256+step*8+t
                        a0,a2,b0,b1=qu[ai],qu[ai+4],ku[bi],ku[bi+4]
                        c0,c1,c2,c3=mma_16816(a0,a0,a2,a2,b0,b1,c0,c1,c2,c3)
                    if g < 4 and t == 0:
                        scores[g] = c0
                consumer_sync(ctx)
                if warp < 4:
                    mr = scores[warp]
                    denom = Float32(1)
                col = warp * 8 + 2 * t
                acc[0] = raw[640 + col].to(Float32)
                acc[1] = raw[640 + col + 1].to(Float32)
                acc[2], acc[3] = acc[0], acc[1]
            else:
                if turn == 0 and part == 0:
                    for j in cutlass.range_constexpr(4):
                        token=warp*4+j
                        if chunk*64+token>=p:
                            kp=cute.make_tensor(kv_base + (2 * bank + token // 32) * 4096, cute.make_layout(4096))
                            vp=cute.make_tensor(kv_base + (4 + 2 * bank + token // 32) * 4096, cute.make_layout(4096))
                            for i in cutlass.range_constexpr(4):
                                off=lane+32*i;kval=Float32(0);vval=Float32(0)
                                if chunk*64+token==p:
                                    kval=raw[512+off].to(Float32);vval=raw[640+off].to(Float32)
                                kp[(token%32)*128+off]=kval.to(BFloat16)
                                vp[(token%32)*128+off]=vval.to(BFloat16)
                    consumer_sync(ctx)
                if warp<8:
                    kt=warp*8+g
                    kp=cute.make_tensor(kv_words + (2 * bank + kt // 32) * 2048, cute.make_layout(2048))
                    c0=Float32(0);c1=Float32(0);c2=Float32(0);c3=Float32(0)
                    for step in cutlass.range_constexpr(8):
                        ai=(g%4)*64+step*8+t;bi=(kt%32)*64+step*8+t
                        a0=qu[ai];a2=qu[ai+4];b0=kp[bi];b1=kp[bi+4]
                        c0,c1,c2,c3=mma_16816(a0,a0,a2,a2,b0,b1,c0,c1,c2,c3)
                    if g<4:
                        if chunk*64+warp*8+2*t>p:c0=Float32(-float('inf'))
                        if chunk*64+warp*8+2*t+1>p:c1=Float32(-float('inf'))
                        scores[g*64+warp*8+2*t]=c0;scores[g*64+warp*8+2*t+1]=c1
                consumer_sync(ctx)
                # Four warps produce one online-softmax state per head. All 16
                # warps multiply four distinct probability rows by eight V columns.
                probs = cute.make_tensor(ctx.scratch_ptr(BFloat16) + 1024 + bank * 256, cute.make_layout(256))
                pu = cute.make_tensor(ctx.scratch_ptr(Uint32) + 512 + bank * 128, cute.make_layout(128))
                corrs = cute.make_tensor(ctx.scratch_ptr(Float32) + 768 + bank * 4, cute.make_layout(4))
                if warp < 4:
                    ss=[]; localmax=Float32(-float('inf'))
                    for i in cutlass.range_constexpr(2):
                        val=scores[warp*64+lane+32*i]; ss.append(val)
                        localmax=cute.math.max(localmax,val)
                    mn=cute.math.max(mr,cute.arch.warp_reduction_max(localmax))
                    corr=softmax_exp2(mul_rn(mr-mn,scale))
                    es=[]
                    for i in cutlass.range_constexpr(2):
                        scaled = mul_rn(ss[i], scale)
                        if cutlass.const_expr(i == 0):
                            scaled_max = mul_rn(mn, scale)
                        e = softmax_exp2(scaled - scaled_max)
                        es.append(e)
                        probs[warp*64+lane+32*i]=e.to(BFloat16)
                    block_sum = es[0] + es[1]
                    for offset in cutlass.range_constexpr(5):
                        block_sum = block_sum + cute.arch.shuffle_sync_bfly(block_sum, offset=1 << offset)
                    denom = add_rn(mul_rn(denom, corr), block_sum)
                    mr=mn
                    if lane==0:
                        corrs[warp]=corr
                consumer_sync(ctx)
                corr=corrs[g%4]
                for z in cutlass.range_constexpr(4):
                    acc[z]=mul_rn(acc[z],corr)
                for step in cutlass.range_constexpr(4):
                    ai=(g%4)*32+step*8+t
                    pa0=pu[ai];pa2=pu[ai+4]
                    # Each half warp supplies eight aligned rows for a transposed
                    # 8x8 matrix. The two matrices form the MMA B operand [16, 8].
                    token = step * 16 + lane % 16
                    vp = kv_base + (4 + 2 * bank + token // 32) * 4096
                    vb0, vb1 = load_b_trans(vp + (token % 32) * 128 + warp * 8)
                    z0,z1,z2,z3=mma_16816(pa0,pa0,pa2,pa2,vb0,vb1,acc[0],acc[1],acc[2],acc[3])
                    acc[0]=z0;acc[1]=z1;acc[2]=z2;acc[3]=z3
            cute.arch.sync_warp()
            if lane==0:cute.arch.mbarrier_arrive(ctx.sem(KV_FREE0+bank))
        dst=model.attn_partial[(layer,kvh,b,part,None)].iterator
        if g<4:
            dim=warp*8+2*t
            dst[g*128+dim]=acc[0]
            dst[g*128+dim+1]=acc[1]
        if warp<4 and lane==0:
            dst[512+2*warp]=mr
            dst[512+2*warp+1]=denom
        consumer_sync(ctx)
        flag=cute.make_tensor(ctx.scratch_ptr(Int32)+800,cute.make_layout(1))
        if warp==0 and lane==0:
            cute.arch.fence_acq_rel_gpu()
            flag[0]=arrive_last(model.bar,ctx.inst(W_SIG_BASE),PARTITIONS)
        consumer_sync(ctx)
        if flag[0]==1:
            if warp<4:
                self.merge_head_gmem(ctx,model,warp)
            consumer_sync(ctx)
            if warp==0 and lane==0:
                signal_add(model.bar,ctx.inst(W_FINAL_SIGNAL))
        cute.arch.sync_warp()
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_PARTIAL))
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_DONE))

    @cute.jit
    def merge_head_gmem(self, ctx, model, h):
        """WHOLE WARP: combine all partitions' (m, s, acc) of q head h in fixed order.

        Lane 0 of warp 0 acquired every arrival and the CTA barrier orders that
        before this warp; one gpu-scope fence, then independent L1-bypassing (.cg)
        loads, all issued before any is consumed.
        """
        d = self.dims
        D, G, lane = d.head_dim, d.gqa, ctx.lane
        layer, kvh, b = ctx.inst(W_LAYER), ctx.inst(W_KV_HEAD), ctx.inst(W_REQUEST)
        cute.arch.fence_acq_rel_gpu()
        ms, ss, xs = [], [], []
        for p in cutlass.range_constexpr(PARTITIONS):
            src = model.attn_partial[(layer, kvh, b, p, None)].iterator
            maximum, total = load_partial_vector(src + G * D + 2 * h, 2)
            ms.append(maximum)
            ss.append(total)
            xs.append(load_partial_vector(src + h * D + 4 * lane, 4))
        m_all = Float32(-float("inf"))
        for p in cutlass.range_constexpr(PARTITIONS):
            m_all = cute.math.max(m_all, ms[p])
        denom = Float32(0.0)
        out = [Float32(0.0) for _ in range(4)]
        for p in cutlass.range_constexpr(PARTITIONS):
            # An empty partition (m = -inf, s = 0) contributes nothing.
            f = Float32(0.0)
            if ms[p] > Float32(-float("inf")):
                f = softmax_exp2(mul_rn(ms[p] - m_all, Float32(self.flash_scale_log2)))
            denom = denom + ss[p] * f
            for i in cutlass.range_constexpr(4):
                out[i] = out[i] + xs[p][i] * f
        inv = reciprocal_rn(denom)
        for i in cutlass.range_constexpr(4):
            model.attn_out[(b, (kvh * G + h) * D + 4 * lane + i)] = mul_rn(out[i], inv).to(BFloat16)

    @cute.jit
    def attention_storer(self,ctx,model):
        page_wait(ctx,AT_RED,STORER)
        if ctx.lane==0:cute.arch.mbarrier_arrive(ctx.sem(SEM_OUTPUT_READY))
        cute.arch.mbarrier_wait(ctx.sem(SEM_PARTIAL),0);mark(ctx,STORE_BEGIN)
        for lid in cutlass.range_constexpr(9):page_release(ctx,lid,STORER)
        page_release(ctx,AT_RED,STORER)
        if ctx.inst(W_PARTITION)==0:
            layer,head,b=ctx.inst(W_LAYER),ctx.inst(W_KV_HEAD),ctx.inst(W_REQUEST)
            raw=ctx.page_tensor(AT_RAW,BFloat16,cute.make_layout(768))
            row=b*(cute.size(model.k_cache,mode=[2])//BATCH)+model.pos[b]
            kr=cute.make_tensor(self.kv_row(model.k_cache,layer,head,row),cute.make_layout(128))
            vr=cute.make_tensor(self.kv_row(model.v_cache,layer,head,row),cute.make_layout(128))
            for i in cutlass.range_constexpr(4):
                off=ctx.lane+32*i;kr[off]=raw[512+off];vr[off]=raw[640+off]
        page_release(ctx,AT_RAW,STORER)
        cute.arch.mbarrier_wait(ctx.sem(SEM_DONE),0);mark(ctx,STORE_END)
