"""B16 native MMA: each active warp reuses A across two M16N8K16 operations.
One ldmatrix.x4 loads both N8 activation groups. Four MMA readerwarps (BA one)
return the two weight/X banks. All16 warps execute numerical epilogues, one
request each; storer owns Down election and final output publication.
Weight banks0..3/4..7 hold16rows/page, and activation banks use8/9.
O andlinear-out have exactlyone producer, so residual addition is direct.
"""
from ...primitives import load_a, load_partial_cg, mma_16816, round_bf16
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.sync import wait_header,wait_ge,arrive_last,signal_tile,signal_add
from Megatemplate.instruction import W_SIG_BASE,W_WAITS
from ..instructions import *
from .events import *
from .raw_loader import RawWeightLoader, K_BANK, S_WFULL, S_FREE

S_INPUT,S_DONE=0,2
S_XFULL,S_NORM=S_WFULL,9
S_PARTIAL,S_LAST=10,11
S_COUNT=12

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
    def matvec_init(self,ctx):
        _,_,_,rows,_,_=self.sm_geometry(ctx)
        cute.arch.mbarrier_init(ctx.sem(S_INPUT),1)
        cute.arch.mbarrier_init(ctx.sem(1),1)
        cute.arch.mbarrier_init(ctx.sem(S_DONE),16)
        for bank in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(ctx.sem(S_WFULL+bank),2)
            # Keep the two reserved slot barriers valid for controller invalidation.
            cute.arch.mbarrier_init(ctx.sem(5+bank),1)
            cute.arch.mbarrier_init(ctx.sem(S_FREE+bank),rows//16)
        cute.arch.mbarrier_init(ctx.sem(S_NORM),BATCH)
        cute.arch.mbarrier_init(ctx.sem(S_PARTIAL),16)
        cute.arch.mbarrier_init(ctx.sem(S_LAST),1)
        return Int32(S_COUNT)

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
            banks=Int32(12)
        return first,count,span,rows,segments,banks

    @cute.jit
    def matvec_dependent_loader(self,ctx,model):
        d,lane,op=self.dims,ctx.lane,ctx.opcode
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        if op==OP_LIN_OUT:
            if lane==0:wait_ge(model.bar,ctx.inst(W_WAITS),STATE_HEADS_PER_BANK * BATCH)
            cute.arch.sync_warp()
        elif op==OP_OPROJ:
            if lane < BATCH:wait_ge(model.bar,ctx.inst(W_WAITS)+lane*self.dims.kv_heads,1)
            cute.arch.sync_warp()
        elif op!=OP_DOWN:
            wait_header(ctx,model.bar)
        else:
            # The first published UpGate stripe also orders the old residual:
            # all UpGate work is transitively downstream of its producer.
            if lane==0:wait_ge(model.bar,ctx.inst(W_WAITS),8)
            cute.arch.sync_warp()
        for lid in cutlass.range_constexpr(8,10):
            page_wait(ctx,lid,LOADER)
        fence_dependency_global()
        fence_proxy_async()
        mark(ctx,LOADER_COPY_BEGIN)
        index=Int32(0)
        for segment in range(segments):
            part=count-segment*span
            if part>span:
                part=span
            for chunk in range((part+K_BANK-1)//K_BANK):
                valid=part-chunk*K_BANK
                if valid>K_BANK:
                    valid=Int32(K_BANK)
                if op==OP_DOWN:
                    if lane<valid//256:
                        wait_ge(model.bar,ctx.inst(W_WAITS)+chunk*2+lane,8)
                    cute.arch.sync_warp()
                    fence_dependency_global()
                if op==OP_LIN_OUT:
                    if lane==0:wait_ge(model.bar,ctx.inst(W_WAITS)+chunk,STATE_HEADS_PER_BANK * BATCH)
                    cute.arch.sync_warp()
                    fence_dependency_global()
                elif op==OP_OPROJ and chunk%3==0:
                    if lane<BATCH:wait_ge(model.bar,ctx.inst(W_WAITS)+lane*self.dims.kv_heads+chunk//3,1)
                    cute.arch.sync_warp()
                    fence_dependency_global()
                bank=index%2
                if index>=2:
                    cute.arch.mbarrier_wait(ctx.sem(S_FREE+bank),((index//2)-1)&1)
                fence_proxy_async()
                # Both loaders contribute to BANK_FULL. The first activation
                # arrival includes the residual bytes consumed by the epilogue.
                if lane==0:
                    transfer=BATCH*valid*2
                    if index==0 and (op==OP_DOWN or op==OP_OPROJ or op==OP_LIN_OUT):
                        transfer=transfer+BATCH*64*2
                    cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_XFULL+bank),transfer)
                cute.arch.sync_warp()
                if index==0 and (op==OP_DOWN or op==OP_OPROJ or op==OP_LIN_OUT):
                    if lane<BATCH:
                        bulk_g2s(self.residual_ptr(ctx)+lane*MAX_RESIDUAL_ROWS,
                                 model.hidden[(lane,None)].iterator+ctx.inst(W_START)*64,128,ctx.sem(S_XFULL+bank))
                if lane==0:
                    col=first+segment*span+chunk*K_BANK
                    src=model.normalized.iterator
                    if op==OP_OPROJ:
                        src=model.attn_out.iterator
                    elif op==OP_LIN_OUT:
                        src=model.lin_core.iterator
                    elif op==OP_DOWN:
                        src=model.silu_out.iterator
                    bulk_g2s(ctx.page_ptr(8+bank,BFloat16),src+col*BATCH,valid*BATCH*2,ctx.sem(S_XFULL+bank))
                cute.arch.sync_warp()
                index=index+1
        mark(ctx,LOADER_COPY_END)

    @cute.jit
    def matvec_consumer(self,ctx,model):
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        warp,lane=ctx.warp,ctx.lane
        group=warp
        g,t=lane//4,lane%4
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(QUARTERS*MAX_TILE_ROWS*BATCH))
        mark(ctx,CONSUMER_READY_BASE+warp)
        if group*16<rows:
            total0,total1,total2,total3=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
            total4,total5,total6,total7=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
            index=Int32(0)
            for segment in range(segments):
                part=count-segment*span
                if part>span:
                    part=span
                c0,c1,c2,c3=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
                c4,c5,c6,c7=Float32(0.0),Float32(0.0),Float32(0.0),Float32(0.0)
                for chunk in range((part+K_BANK-1)//K_BANK):
                    valid=part-chunk*K_BANK
                    if valid>K_BANK:
                        valid=Int32(K_BANK)
                    bank=index%2
                    if warp==0:kv_mark(ctx,index,4)
                    cute.arch.mbarrier_wait(ctx.sem(S_WFULL+bank),(index//2)&1)
                    if warp==0:kv_mark(ctx,index,5)
                    if group*16<rows:
                        arow=group*16+(lane//8%2)*8+lane%8
                        acol=(lane//16)*8
                        # Four matrices in one x4 load: [N0K0,N0K8,N8K0,N8K8].
                        # Rows0..15 and16..31 supply the two distinct N8 groups.
                        bp=ctx.page_ptr(8+bank,BFloat16)+(lane%8+(lane//16)*8)*8+(lane//8%2)*128
                        ap = (ctx.page_ptr(bank * 4 + group, BFloat16)
                              + (arow % 16) * 8 + (acol // 8) * 128)
                        if valid==K_BANK:
                            for step in cutlass.range_constexpr(K_BANK//16):
                                a0,a1,a2,a3=load_a(ap+step*256)
                                b0,b1,b2,b3=load_a(bp+step*256)
                                c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                                c4,c5,c6,c7=mma_16816(a0,a1,a2,a3,b2,b3,c4,c5,c6,c7)
                        else:
                            for step in range(valid//16):
                                a0,a1,a2,a3=load_a(ap+step*256)
                                b0,b1,b2,b3=load_a(bp+step*256)
                                c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                                c4,c5,c6,c7=mma_16816(a0,a1,a2,a3,b2,b3,c4,c5,c6,c7)
                    cute.arch.sync_warp()
                    if warp==0:kv_mark(ctx,index,6)
                    if lane==0:
                        cute.arch.mbarrier_arrive(ctx.sem(S_FREE+bank))
                        if index+2>=banks:
                            # All producers have completed this bank's last
                            # transfer. Four actual readers (BA one) supply
                            # exactly16 page arrivals before any successor use.
                            arrivals=self.cfg.consumer_warps//(rows//16)
                            for lid in cutlass.range_constexpr(4):
                                ctx.finish_page(bank*4+lid,arrivals)
                            ctx.finish_page(8+bank,arrivals)
                    if warp==0 and index+2>=banks:
                        kv_mark(ctx,index,7)  # warp0 arrival only, not final release
                    index=index+1
                total0=total0+c0;total1=total1+c1;total2=total2+c2;total3=total3+c3
                total4=total4+c4;total5=total5+c5;total6=total6+c6;total7=total7+c7
            if group*16<rows:
                # PTX m16n8k16: lane(group=g,thread=t) owns two adjacent
                # N columns, two rows separated by8. Eight active requests fill every column of an N8 MMA.
                if 2*t<BATCH:
                    # The four request pairs select distinct sets of eight banks.
                    # XOR permutes the same 64 columns when the epilogue reads.
                    row0 = (group * 16 + g) ^ (t * 8)
                    row8 = (group * 16 + g + 8) ^ (t * 8)
                    base = 2 * t * MAX_TILE_ROWS
                    upper = base + 8 * MAX_TILE_ROWS
                    out[base + row0] = total0
                    out[base + MAX_TILE_ROWS + row0] = total1
                    out[base + row8] = total2
                    out[base + MAX_TILE_ROWS + row8] = total3
                    out[upper + row0] = total4
                    out[upper + MAX_TILE_ROWS + row0] = total5
                    out[upper + row8] = total6
                    out[upper + MAX_TILE_ROWS + row8] = total7
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        self.sm_parallel_epilogue(ctx,model,out)
        cute.arch.sync_warp()
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0:
            cute.arch.mbarrier_arrive(ctx.sem(S_DONE))

    @cute.jit
    def sm_parallel_epilogue(self,ctx,model,out):
        # All outputs are staged before the512-thread barrier above. Warp b
        # owns request b, so loads are contiguous in the request-major scratch.
        d=self.dims
        op,lane,b=ctx.opcode,ctx.lane,ctx.warp
        block=ctx.inst(W_START)
        rows=self.out_rows(ctx)
        bank_xor = ((b // 2) % 4) * 8
        for store_group in cutlass.range_constexpr(2):
            local=lane+32*store_group
            value=Float32(0.0)+out[b*MAX_TILE_ROWS+(local ^ bank_xor)]
            if op==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
                if local<BA_ROWS:
                    r=block*BA_ROWS+local
                    if r<d.linear_value_heads:
                        model.lin_ba[(b,0,r)]=round_bf16(value)
                    else:
                        model.lin_ba[(b,1,r-d.linear_value_heads)]=round_bf16(value)
            elif op==OP_LMHEAD:
                model.logits[(b,block*OUT_ROWS[OP_LMHEAD]+local)]=round_bf16(value)
            elif op==OP_UPGATE:
                if local<rows:
                    g=round_bf16(value)
                    u=round_bf16(Float32(0.0)+out[b*MAX_TILE_ROWS+((rows + local) ^ bank_xor)])
                    silu=round_bf16(g/(Float32(1.0)+cute.math.exp(-g)))
                    model.silu_out[((block*rows+local)//8,b,local%8)]=(silu*u).to(BFloat16)
            elif local<rows:
                row=block*rows+local
                if op==OP_QKV:
                    model.qkv_out[(b,row)]=value.to(BFloat16)
                elif op==OP_LIN_IN:
                    if ctx.inst(W_CHUNK)==0:
                        model.lin_qkv[(b,row)]=value.to(BFloat16)
                    elif ctx.inst(W_CHUNK)==1:
                        model.lin_z[(b,row)]=value.to(BFloat16)
                elif op==OP_OPROJ or op==OP_LIN_OUT:
                    # These opcodes have exactly one contraction task per tile.
                    # Retain the original zero+partial and BF16 boundaries.
                    residual=cute.make_tensor(self.residual_ptr(ctx),cute.make_layout(MAX_RESIDUAL_ROWS*BATCH))
                    acc=Float32(0.0)+value
                    model.hidden[(b,row)]=(residual[b*MAX_RESIDUAL_ROWS+local].to(Float32)+round_bf16(acc)).to(BFloat16)
                else:
                    model.down_part[(b,ctx.inst(W_CHUNK),row)]=value
        cute.arch.sync_warp()
        if op==OP_DOWN:
            if lane==0:cute.arch.mbarrier_arrive(ctx.sem(S_PARTIAL))
            cute.arch.mbarrier_wait(ctx.sem(S_LAST),0)
            flag=cute.make_tensor(ctx.scratch_ptr(Int32)+SCRATCH_RMS//4,cute.make_layout(1))
            if flag[0]==1:
                residual=cute.make_tensor(self.residual_ptr(ctx),cute.make_layout(MAX_RESIDUAL_ROWS*BATCH))
                for store_group in cutlass.range_constexpr(2):
                    local=lane+32*store_group
                    if local<rows:
                        row=block*rows+local
                        acc=Float32(0.0)
                        if op==OP_DOWN:
                            parts=[]
                            for chunk in cutlass.range_constexpr(DOWN_CHUNKS):
                                parts.append(load_partial_cg((model.down_part[(b,chunk,None)].iterator+row).toint()))
                            for chunk in cutlass.range_constexpr(DOWN_CHUNKS):
                                acc=acc+parts[chunk]
                        else:
                            mixed=[]
                            for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                mixed.append(load_partial_cg((model.mix_part[(b,chunk,None)].iterator+row).toint()))
                            for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                acc=acc+mixed[chunk]
                        model.hidden[(b,row)]=(residual[b*MAX_RESIDUAL_ROWS+local].to(Float32)+round_bf16(acc)).to(BFloat16)

    @cute.jit
    def matvec_storer(self,ctx,model):
        op,lane,block=ctx.opcode,ctx.lane,ctx.inst(W_START)
        for lid in cutlass.range_constexpr(SPARE_FIRST,NUM_PAGES):
            page_wait(ctx,lid,STORER)
            page_release(ctx,lid,STORER)
        last=Int32(0)
        if op==OP_DOWN:
            cute.arch.mbarrier_wait(ctx.sem(S_PARTIAL),0)
            if lane==0:
                # Acquire all earlier partial publications, transfer this
                # acquire to consumer warps through S_LAST before final reads.
                last=arrive_last(model.bar,ctx.inst(W_RED_BASE)+block,ctx.inst(W_N_CHUNKS))
                flag=cute.make_tensor(ctx.scratch_ptr(Int32)+SCRATCH_RMS//4,cute.make_layout(1))
                flag[0]=last
                cute.arch.mbarrier_arrive(ctx.sem(S_LAST))
        cute.arch.mbarrier_wait(ctx.sem(S_DONE),0)
        mark(ctx,STORE_BEGIN)
        if op==OP_DOWN:
            if lane==0 and last==1:signal_tile(ctx,model.bar,block)
            mark(ctx,SIGNAL)
        elif op==OP_OPROJ or op==OP_LIN_OUT:
            if lane==0:signal_tile(ctx,model.bar,block)
            mark(ctx,SIGNAL)
        elif op==OP_LIN_IN:
            count=Int32(1)
            if ctx.inst(W_CHUNK)==2:
                count=Int32(BA_ROWS)
            elif ctx.inst(W_CHUNK)==0 and block*OUT_ROWS[OP_LIN_IN]<2*self.dims.linear_key_dim:
                count=Int32(self.dims.linear_gqa)
            if lane<count:signal_add(model.bar,ctx.inst(W_SIG_BASE)+lane)
            mark(ctx,SIGNAL)
        elif op!=OP_LMHEAD:
            if lane==0:signal_tile(ctx,model.bar,block)
            mark(ctx,SIGNAL)
        mark(ctx,STORE_END)
