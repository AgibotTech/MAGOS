"""B2 native MMA N8 with two output columns per tile for the active requests.
Weight banks use pages0..7 and8..15; activation banks use16/17.
Actual MMA readers provide FREE/page arrivals; all16 consumers provide DONE.
"""
from ...primitives import add_rn, load_a, load_b, mma_16816, mul_rn, round_bf16, weight_ptr
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32,Uint32
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.sync import wait_header,arrive_last,signal_tile,signal_add
from Megatemplate.instruction import W_SIG_BASE
from ..instructions import *
from .events import *
from .raw_loader import RawWeightLoader, K_BANK, S_WFULL, S_FREE

S_INPUT,S_DONE=0,2
S_XFULL,S_NORM=5,9
S_COUNT=10

assert OPROJ_CHUNKS == LIN_OUT_CHUNKS
MIX_CHUNKS = OPROJ_CHUNKS
QUARTERS = 1


class MatvecRoles(RawWeightLoader):
    @cute.jit
    def out_rows(self, ctx):
        op = ctx.opcode
        rows = Int32(OUT_ROWS[OP_QKV])
        if op == OP_UPGATE:
            rows = Int32(OUT_ROWS[OP_UPGATE])
        elif op == OP_DOWN:
            rows = Int32(OUT_ROWS[OP_DOWN])
        elif op == OP_LMHEAD:
            rows = Int32(OUT_ROWS[OP_LMHEAD])
        return rows

    @cute.jit
    def residual_ptr(self, ctx):
        return ctx.scratch_ptr(BFloat16) + SCRATCH_RESIDUAL // 2

    @cute.jit
    def row_sum(self, out, row, request: cutlass.Constexpr):
        value = Float32(0.0)
        for q in cutlass.range_constexpr(QUARTERS):
            value = value + out[(row * QUARTERS + q) * BATCH + request]
        return value

    @cute.jit
    def matvec_init(self,ctx):
        _,_,_,rows,_,_=self.sm_geometry(ctx)
        cute.arch.mbarrier_init(ctx.sem(S_INPUT),1)
        cute.arch.mbarrier_init(ctx.sem(1),1)
        cute.arch.mbarrier_init(ctx.sem(S_DONE),16)
        for bank in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(ctx.sem(S_WFULL+bank),1)
            cute.arch.mbarrier_init(ctx.sem(S_XFULL+bank),1)
            cute.arch.mbarrier_init(ctx.sem(S_FREE+bank),rows//16)
        cute.arch.mbarrier_init(ctx.sem(S_NORM),BATCH)
        return Int32(S_COUNT)

    @cute.jit
    def sm_x(self,ctx,bank,request):
        p=ctx.page_ptr(16+bank,BFloat16)+request*(K_BANK+8)
        return cute.make_ptr(BFloat16,p.toint(),cute.AddressSpace.smem,assumed_align=16)

    @cute.jit
    def sm_words(self,p):
        return cute.make_tensor(cute.make_ptr(Uint32,p.toint(),cute.AddressSpace.smem,assumed_align=4),cute.make_layout(2048))

    @cute.jit
    def sm_geometry(self,ctx):
        first=Int32(0)
        count=Int32(self.dims.hidden)
        span=Int32(self.dims.hidden)
        rows=Int32(64)
        if ctx.opcode==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
            rows=Int32(BA_ROWS)
        if ctx.opcode==OP_OPROJ or ctx.opcode==OP_LIN_OUT:
            count=Int32(self.dims.q_dim)
            span=count
        elif ctx.opcode==OP_DOWN:
            first=ctx.inst(W_CHUNK)*DOWN_K
            count=Int32(DOWN_K)
            if first+count>self.dims.inter:
                count=self.dims.inter-first
            span=count
        elif ctx.opcode==OP_QKV:
            if ctx.inst(W_START)*OUT_ROWS[OP_QKV]>=self.dims.q_gate_dim:
                span=Int32(KV_REDUCE_K)
        elif ctx.opcode==OP_LIN_IN:
            if ctx.inst(W_CHUNK)==2:
                # Actual48-row HF GEMM uses3 split-K segments.96 captured
                # A/B projections are bitwise exact only at1728/1728/1664.
                span=Int32(KV_REDUCE_K)
        segments=Int32(1)
        banks=(count+K_BANK-1)//K_BANK
        if span<count:
            segments=Int32(3)
            banks=Int32(3*((span+K_BANK-1)//K_BANK))
        return first,count,span,rows,segments,banks

    @cute.jit
    def matvec_dependent_loader(self,ctx,model):
        d,lane,op=self.dims,ctx.lane,ctx.opcode
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        wait_header(ctx,model.bar)
        for lid in cutlass.range_constexpr(16,18):
            page_wait(ctx,lid,LOADER)
        fence_dependency_global()
        fence_proxy_async()
        mark(ctx,LOADER_COPY_BEGIN)
        if op==OP_DOWN or op==OP_OPROJ or op==OP_LIN_OUT:
            if lane==0:
                cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_INPUT),BATCH*64*2)
            cute.arch.sync_warp()
            if lane<BATCH:
                bulk_g2s(self.residual_ptr(ctx)+lane*MAX_RESIDUAL_ROWS,
                         model.hidden[(lane,None)].iterator+ctx.inst(W_START)*64,128,ctx.sem(S_INPUT))
        else:
            if lane==0:
                cute.arch.mbarrier_arrive(ctx.sem(S_INPUT))
        index=Int32(0)
        for segment in range(segments):
            part=count-segment*span
            if part>span:
                part=span
            for chunk in range((part+K_BANK-1)//K_BANK):
                valid=part-chunk*K_BANK
                if valid>K_BANK:
                    valid=Int32(K_BANK)
                bank=index%2
                if index>=2:
                    cute.arch.mbarrier_wait(ctx.sem(S_FREE+bank),((index//2)-1)&1)
                fence_proxy_async()
                if lane==0:
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_XFULL+bank),BATCH*valid*2)
                cute.arch.sync_warp()
                if lane<BATCH:
                    col=first+segment*span+chunk*K_BANK
                    src=model.normalized[(lane,None)].iterator
                    if op==OP_OPROJ:
                        src=model.attn_out[(lane,None)].iterator
                    elif op==OP_LIN_OUT:
                        src=model.lin_core[(lane,None)].iterator
                    elif op==OP_DOWN:
                        src=model.silu_out[(lane,None)].iterator
                    bulk_g2s(self.sm_x(ctx,bank,lane),src+col,valid*2,ctx.sem(S_XFULL+bank))
                cute.arch.sync_warp()
                index=index+1
        mark(ctx,LOADER_COPY_END)

    @cute.jit
    def sm_rstd(self,ctx,model):
        """One warp per request reproduces Torch512-thread arithmetic exactly.

        Each lane evaluates16 virtual thread partials, then the same half-tree
        and ascending warp reduction. Both requests progress concurrently;
        one final CTA barrier replaces theserial-request CTA barriers.
        """
        warp,lane=ctx.warp,ctx.lane
        rstd=Float32(0)
        if warp==0:mark(ctx,RMS_BEGIN)
        if warp<BATCH:
            virtual=[]
            for v in cutlass.range_constexpr(16):
                accum=[Float32(0),Float32(0),Float32(0),Float32(0)]
                for j in cutlass.range_constexpr(3):
                    offset=(lane+32*v+512*j)*4
                    if offset<5120:
                        for k in cutlass.range_constexpr(4):
                            x=model.hidden[warp,offset+k].to(Float32)
                            accum[k]=add_rn(accum[k],mul_rn(x,x))
                virtual.append(add_rn(add_rn(add_rn(accum[0],accum[1]),accum[2]),accum[3]))
            for level in cutlass.range_constexpr(4):
                offset=8>>level
                for v in cutlass.range_constexpr(offset):virtual[v]=add_rn(virtual[v],virtual[v+offset])
            ss=virtual[0]
            for i in cutlass.range_constexpr(5):ss=add_rn(ss,cute.arch.shuffle_sync_down(ss,offset=1<<i))
            ss=cute.arch.shuffle_sync(ss,0)
            rstd=cute.math.rsqrt(add_rn(mul_rn(ss,Float32(1/5120)),Float32(self.dims.eps)))
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        if warp==0:mark(ctx,RMS_END)
        return rstd

    @cute.jit
    def sm_normalize(self,ctx,model,bank,col,valid,rstd):
        request,lane=ctx.warp,ctx.lane
        x=cute.make_tensor(self.sm_x(ctx,bank,request),cute.make_layout(K_BANK))
        wp=weight_ptr(model, ctx.inst(W_LAYER), weight_slots.ATTN_NORM)
        if ctx.opcode==OP_UPGATE:
            wp=weight_ptr(model, ctx.inst(W_LAYER), weight_slots.MLP_NORM)
        elif ctx.opcode==OP_LMHEAD:
            wp=model.ln_final.iterator
        for j in cutlass.range_constexpr(2):
            offset=lane*8+j*256
            if offset<valid:
                xs=cute.make_tensor(x.iterator+offset,cute.make_layout(8))
                ws=cute.make_tensor(wp+col+offset,cute.make_layout(8))
                xf=cute.make_fragment_like(xs);wf=cute.make_fragment_like(ws)
                cute.autovec_copy(xs,xf);cute.autovec_copy(ws,wf)
                for k in cutlass.range_constexpr(8):
                    value=mul_rn(mul_rn(xf[k].to(Float32),rstd),add_rn(Float32(1.0),wf[k].to(Float32)))
                    xf[k]=value.to(BFloat16)
                cute.autovec_copy(xf,xs)
        cute.arch.sync_warp()
        if lane==0:
            cute.arch.mbarrier_arrive(ctx.sem(S_NORM))

    @cute.jit
    def matvec_consumer(self,ctx,model):
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        warp,lane=ctx.warp,ctx.lane
        group=warp
        quarter=Int32(0)
        g,t=lane//4,lane%4
        request_base=Int32(0)
        cute.arch.mbarrier_wait(ctx.sem(S_INPUT),0)
        rstd=Float32(0.0)
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(QUARTERS*MAX_TILE_ROWS*BATCH))
        mark(ctx,CONSUMER_READY_BASE+warp)
        if group*16<rows:
            total0,total1,total2,total3=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
            index=Int32(0)
            for segment in range(segments):
                part=count-segment*span
                if part>span:
                    part=span
                c0,c1,c2,c3=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
                for chunk in range((part+K_BANK-1)//K_BANK):
                    valid=part-chunk*K_BANK
                    if valid>K_BANK:
                        valid=Int32(K_BANK)
                    bank=index%2
                    if warp==0:kv_mark(ctx,index,4)
                    cute.arch.mbarrier_wait(ctx.sem(S_WFULL+bank),(index//2)&1)
                    cute.arch.mbarrier_wait(ctx.sem(S_XFULL+bank),(index//2)&1)
                    if warp==0:kv_mark(ctx,index,5)
                    if group*16<rows:
                        arow=group*16+(lane//8%2)*8+lane%8
                        acol=(lane//16)*8
                        bp=self.sm_x(ctx,bank,lane%2)+(lane//8%2)*8
                        # Each reader consumes its M16 tile from two M16 x K256 pages.
                        lane_offset = (arow % 16) * 8 + (acol // 8) * 128
                        for half in cutlass.range_constexpr(2):
                            ap = ctx.page_ptr(bank * 8 + group * 2 + half, BFloat16) + lane_offset
                            if valid >= (half + 1) * 256:
                                for step in cutlass.range_constexpr(16):
                                    a0,a1,a2,a3=load_a(ap+step*256)
                                    b0,b1=load_b(bp+half*256+step*16)
                                    c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                            elif valid > half * 256:
                                for step in range((valid-half*256)//16):
                                    a0,a1,a2,a3=load_a(ap+step*256)
                                    b0,b1=load_b(bp+half*256+step*16)
                                    c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                    cute.arch.sync_warp()
                    if warp==0:kv_mark(ctx,index,6)
                    if group*16<rows and lane==0:
                        # Only the warps that read this bank signal it, so the
                        # S_FREE phase and the page release both total
                        # consumer_warps arrivals per instruction.
                        cute.arch.mbarrier_arrive(ctx.sem(S_FREE+bank))
                        if index+2>=banks:
                            # All producers have completed this bank's last
                            # transfer. Four actual readers (BA one) supply
                            # exactly16 page arrivals before any successor use.
                            arrivals=self.cfg.consumer_warps//(rows//16)
                            for lid in cutlass.range_constexpr(8):
                                ctx.finish_page(bank*8+lid,arrivals)
                            ctx.finish_page(16+bank,arrivals)
                    if warp==0 and index+2>=banks:
                        kv_mark(ctx,index,7)  # warp0 arrival only, not final release
                    index=index+1
                total0=total0+c0;total1=total1+c1;total2=total2+c2;total3=total3+c3
            if group*16<rows:
                # PTX m16n8k16: lane(group=g,thread=t) owns two adjacent
                # N columns, two rows separated by8. Only the first two output columns are stored.
                if 2*t<BATCH:
                    out[((group*16+g)*QUARTERS+quarter)*BATCH+request_base+2*t]=total0
                    out[((group*16+g)*QUARTERS+quarter)*BATCH+request_base+2*t+1]=total1
                    out[((group*16+g+8)*QUARTERS+quarter)*BATCH+request_base+2*t]=total2
                    out[((group*16+g+8)*QUARTERS+quarter)*BATCH+request_base+2*t+1]=total3
        cute.arch.sync_warp()
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:
            cute.arch.mbarrier_arrive(ctx.sem(S_DONE))

    @cute.jit
    def matvec_storer(self,ctx,model):
        d=self.dims
        op,lane,block,layer=ctx.opcode,ctx.lane,ctx.inst(W_START),ctx.inst(W_LAYER)
        for lid in cutlass.range_constexpr(SPARE_FIRST,NUM_PAGES):
            page_wait(ctx,lid,STORER)
            page_release(ctx,lid,STORER)
        cute.arch.mbarrier_wait(ctx.sem(S_DONE),0)
        # Pages0..17 were returned by actual readers on their last bank use.
        mark(ctx, STORE_BEGIN)
        out = cute.make_tensor(ctx.scratch_ptr(Float32) + SCRATCH_OUT // 4,
                               cute.make_layout(QUARTERS * MAX_TILE_ROWS * BATCH))
        residual = cute.make_tensor(self.residual_ptr(ctx),
                                    cute.make_layout(MAX_RESIDUAL_ROWS * BATCH))
        rows = self.out_rows(ctx)
        for store_group in cutlass.range_constexpr(2):
            local=lane+32*store_group
            if op == OP_LIN_IN and ctx.inst(W_CHUNK) == 2:
                if local < BA_ROWS:
                    r = block * BA_ROWS + local
                    for b in cutlass.range_constexpr(BATCH):
                        value = round_bf16(self.row_sum(out, local, b))
                        if r < d.linear_value_heads:
                            model.lin_ba[(b, 0, r)] = value
                        else:
                            model.lin_ba[(b, 1, r - d.linear_value_heads)] = value
            elif op == OP_LMHEAD:
                for b in cutlass.range_constexpr(BATCH):
                    model.logits[(b, block * OUT_ROWS[OP_LMHEAD] + local)] = \
                        round_bf16(self.row_sum(out, local, b))
            elif op == OP_UPGATE:
                if local < rows:
                    for b in cutlass.range_constexpr(BATCH):
                        g = round_bf16(self.row_sum(out, local, b))
                        u = round_bf16(self.row_sum(out, rows + local, b))
                        silu = round_bf16(g / (Float32(1.0) + cute.math.exp(-g)))
                        model.silu_out[(b, block * rows + local)] = (silu * u).to(BFloat16)
            elif local < rows:
                row = block * rows + local
                for b in cutlass.range_constexpr(BATCH):
                    y = self.row_sum(out, local, b)
                    if op == OP_QKV:
                        model.qkv_out[(b, row)] = y.to(BFloat16)
                    elif op == OP_LIN_IN:
                        if ctx.inst(W_CHUNK) == 0:
                            model.lin_qkv[(b, row)] = y.to(BFloat16)
                        elif ctx.inst(W_CHUNK) == 1:
                            model.lin_z[(b, row)] = y.to(BFloat16)
                    elif op == OP_OPROJ or op == OP_LIN_OUT:
                        model.mix_part[(b, ctx.inst(W_CHUNK), row)] = y
                    else:
                        model.down_part[(b, ctx.inst(W_CHUNK), row)] = y
        cute.arch.sync_warp()
        # Three opcodes reduce FP32 partials across contraction chunks: Down over
        # the intermediate, O and out_proj over their 6144-wide inputs, which do
        # not fit one page. The last arriving chunk sums in chunk order and adds
        # the residual once, for every request.
        if op == OP_DOWN or op == OP_OPROJ or op == OP_LIN_OUT:
            last = Int32(0)
            if lane == 0:
                last = arrive_last(model.bar, ctx.inst(W_RED_BASE) + block, ctx.inst(W_N_CHUNKS))
            last = cute.arch.shuffle_sync(last, 0)
            cute.arch.sync_warp()
            if last == 1:
                for store_group in cutlass.range_constexpr(2):
                    local=lane+32*store_group
                    if local < rows:
                        row = block * rows + local
                        for b in cutlass.range_constexpr(BATCH):
                            acc = Float32(0.0)
                            if op == OP_DOWN:
                                parts = []
                                for chunk in cutlass.range_constexpr(DOWN_CHUNKS):
                                    parts.append(model.down_part[(b, chunk, row)])
                                for chunk in cutlass.range_constexpr(DOWN_CHUNKS):
                                    acc = acc + parts[chunk]
                            else:
                                mixed = []
                                for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                    mixed.append(model.mix_part[(b, chunk, row)])
                                for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                    acc = acc + mixed[chunk]
                            model.hidden[(b, row)] = (
                                residual[b * MAX_RESIDUAL_ROWS + local].to(Float32)
                                + round_bf16(acc)).to(BFloat16)
                cute.arch.sync_warp()
                if lane == 0:
                    signal_tile(ctx, model.bar, block)
                mark(ctx, SIGNAL)
        elif op == OP_LIN_IN:
            # The preceding sync orders every request's stores before each
            # publishing lane. Counters match the explicit DAG publications.
            count = Int32(1)
            if ctx.inst(W_CHUNK) == 2:
                count = Int32(BA_ROWS)
            elif ctx.inst(W_CHUNK) == 0 and block*OUT_ROWS[OP_LIN_IN] < 2*d.linear_key_dim:
                count = Int32(d.linear_gqa)
            if lane < count:
                signal_add(model.bar, ctx.inst(W_SIG_BASE)+lane)
            mark(ctx, SIGNAL)
        elif op != OP_LMHEAD:
            if lane == 0:
                signal_tile(ctx, model.bar, block)
            mark(ctx, SIGNAL)
        mark(ctx, STORE_END)
