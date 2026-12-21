"""Batch-1 MMA over raw checkpoint rows, with eight warp partitions along K."""
from ...primitives import load_a, load_partial_cg, mma_16816, round_bf16, weight_ptr
from ... import weights as weight_slots
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16,Float32,Int32,Uint32
from Megatemplate.copy import bulk_g2s,fence_proxy_async,fence_dependency_global
from Megatemplate.sync import wait_header,arrive_last,signal_tile,signal_add
from Megatemplate.instruction import W_SIG_BASE
from ..instructions import *
from .events import *
from .tiled_raw_loader import RawWeightLoader, K_BANK, S_WFULL, S_FREE
from .. import page_layout as pg
from ..instructions import WARP_K_PARTITIONS

S_XFULL, S_DONE = 4, 5
S_PARTIAL, S_LAST = 6, 7
S_COUNT = 8

assert OPROJ_CHUNKS == LIN_OUT_CHUNKS
MIX_CHUNKS = OPROJ_CHUNKS
QUARTERS = 1


@cute.jit
def is_rms(op):
    """Opcodes that normalise their input in place before the matvec."""
    return (op == OP_QKV or op == OP_UPGATE or op == OP_LMHEAD or op == OP_LIN_IN)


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
    def matvec_init(self,ctx):
        _,_,_,rows,_,_=self.sm_geometry(ctx)
        cute.arch.mbarrier_init(ctx.sem(S_XFULL),1)
        cute.arch.mbarrier_init(ctx.sem(S_DONE),1)
        for bank in cutlass.range_constexpr(2):
            cute.arch.mbarrier_init(ctx.sem(S_WFULL+bank),1)
            cute.arch.mbarrier_init(ctx.sem(S_FREE+bank),(rows//16)*WARP_K_PARTITIONS)
        cute.arch.mbarrier_init(ctx.sem(S_PARTIAL),BATCH)
        cute.arch.mbarrier_init(ctx.sem(S_LAST),1)
        count = Int32(S_COUNT)
        if ctx.opcode == OP_LIN_IN and ctx.inst(W_CHUNK) == 0:
            cute.arch.mbarrier_init(ctx.sem(QKV_CONV_SEM),1)
            count = Int32(QKV_CONV_SEM + 1)
        return count

    @cute.jit
    def sm_x(self,ctx,bank,request):
        p=ctx.page_ptr(16+bank,BFloat16)+request*(K_BANK+8)
        if ctx.opcode == OP_DOWN:
            p = ctx.page_ptr(pg.LAST_FULL_PAGE + pg.FULL_PAGES * bank, BFloat16) + pg.ACTIVATION_OFFSET
        return cute.make_ptr(BFloat16,p.toint(),cute.AddressSpace.smem,assumed_align=16)

    @cute.jit
    def sm_words(self,p):
        return cute.make_tensor(cute.make_ptr(Uint32,p.toint(),cute.AddressSpace.smem,assumed_align=4),cute.make_layout(2048))

    @cute.jit
    def sm_geometry(self,ctx):
        first=Int32(0)
        count=Int32(self.dims.hidden)
        span=Int32(self.dims.hidden)
        rows=self.out_rows(ctx)
        if ctx.opcode==OP_UPGATE:
            rows=2*rows
        if ctx.opcode==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
            rows=Int32(BA_ROWS)
        if ctx.opcode==OP_OPROJ or ctx.opcode==OP_LIN_OUT:
            count = self.dims.q_dim // ctx.inst(W_N_CHUNKS)
            first=ctx.inst(W_CHUNK)*count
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
                # The 48-row HF GEMM uses3 split-K segments.96 captured
                # A/B projections are bitwise exact only at1728/1728/1664.
                span=Int32(KV_REDUCE_K)
        segments=Int32(1)
        banks=(count+K_BANK-1)//K_BANK
        if span<count:
            segments=Int32(3)
            banks=2*((span+K_BANK-1)//K_BANK)+(count-2*span+K_BANK-1)//K_BANK
        return first,count,span,rows,segments,banks

    @cute.jit
    def matvec_dependent_loader(self,ctx,model):
        # Cached rows are pinned to page 20 for this worker and boundary.
        if ctx.inst(W_REUSE_NORM) == 0:
            if self.is_input_projection(ctx):
                page_wait(ctx, 17, LOADER)
                fence_proxy_async()
                if ctx.lane == 0:
                    slot = Int32(weight_slots.ATTN_NORM)
                    if ctx.opcode == OP_UPGATE:
                        slot = Int32(weight_slots.MLP_NORM)
                    sem = ctx.sem(S_XFULL)
                    cute.arch.mbarrier_arrive_and_expect_tx(sem, 20480)
                    if ctx.opcode == OP_LMHEAD:
                        bulk_g2s(ctx.page_ptr(17,BFloat16),model.ln_final.iterator,10240,sem)
                    else:
                        bulk_g2s(ctx.page_ptr(17,BFloat16),weight_ptr(model,ctx.inst(W_LAYER),slot),10240,sem)
                wait_header(ctx, model.bar)
                page_wait(ctx, 16, LOADER)
                fence_dependency_global()
                fence_proxy_async()
                if ctx.lane == 0:
                    bulk_g2s(ctx.page_ptr(16, BFloat16), model.hidden[(0,None)].iterator, 10240, ctx.sem(S_XFULL))
            else:
                self.load_activations(ctx, model)

    @cute.jit
    def load_activations(self,ctx,model):
        d,lane,op=self.dims,ctx.lane,ctx.opcode
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        wait_header(ctx,model.bar)
        if op == OP_DOWN:
            page_wait(ctx, pg.LAST_FULL_PAGE, LOADER)
            page_wait(ctx, pg.FULL_PAGES + pg.LAST_FULL_PAGE, LOADER)
        else:
            for lid in cutlass.range_constexpr(16,18):
                page_wait(ctx,lid,LOADER)
        fence_dependency_global()
        fence_proxy_async()
        mark(ctx,LOADER_COPY_BEGIN)
        if lane == 0:
            src=model.hidden[(0,None)].iterator
            if op==OP_OPROJ:
                src=model.attn_out[(0,None)].iterator
            elif op==OP_LIN_OUT:
                src=model.lin_core[(0,None)].iterator
            elif op==OP_DOWN:
                src=model.silu_out[(0,None)].iterator
            prefix=count
            if prefix>5120:
                prefix=Int32(5120)
            if op == OP_DOWN:
                prefix = Int32(pg.ACTIVATION_CAPACITY)
            nbytes=count*2
            if is_rms(op):
                nbytes=nbytes+10240
            cute.arch.mbarrier_arrive_and_expect_tx(ctx.sem(S_XFULL),nbytes)
            if is_rms(op):
                gamma=model.ln_final.iterator
                if op==OP_UPGATE:
                    gamma=weight_ptr(model,ctx.inst(W_LAYER),weight_slots.MLP_NORM)
                elif op!=OP_LMHEAD:
                    gamma=weight_ptr(model,ctx.inst(W_LAYER),weight_slots.ATTN_NORM)
                bulk_g2s(self.sm_x(ctx,1,0),gamma,10240,ctx.sem(S_XFULL))
            bulk_g2s(self.sm_x(ctx,0,0),src+first,prefix*2,ctx.sem(S_XFULL))
            if count>prefix:
                bulk_g2s(self.sm_x(ctx,1,0),src+first+prefix,(count-prefix)*2,ctx.sem(S_XFULL))
        mark(ctx,LOADER_COPY_END)

    @cute.jit
    def matvec_consumer(self,ctx,model):
        first,count,span,rows,segments,banks=self.sm_geometry(ctx)
        warp,lane=ctx.warp,ctx.lane
        group=warp//WARP_K_PARTITIONS
        k_partition=warp%WARP_K_PARTITIONS
        g,t=lane//4,lane%4
        request_base=Int32(0)
        if ctx.inst(W_REUSE_NORM) == 0:
            cute.arch.mbarrier_wait(ctx.sem(S_XFULL),0)
            if is_rms(ctx.opcode):
                self.normalize_tile_input(ctx)
        out=cute.make_tensor(ctx.scratch_ptr(Float32)+SCRATCH_OUT//4,cute.make_layout(WARP_K_PARTITIONS*MAX_TILE_ROWS*BATCH))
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
                    if warp==0:kv_mark(ctx,index,5)
                    if group*16<rows:
                        ap=self.sm_weight(ctx,bank,group*16+(lane//8%2)*8+lane%8)
                        ap=ap+(lane//16)*8
                        offset=segment*span+chunk*K_BANK
                        xp=self.sm_x(ctx,0,0)+offset
                        split = Int32(5120)
                        if ctx.opcode == OP_DOWN:
                            split = Int32(pg.ACTIVATION_CAPACITY)
                        if offset >= split:
                            xp=self.sm_x(ctx,1,0)+(offset-split)
                        if is_rms(ctx.opcode):
                            xp=ctx.page_ptr(NORM_CACHE_PAGE,BFloat16)+offset
                        bp=xp+(lane%4)*2
                        stride = Int32(16)
                        if ctx.opcode == OP_DOWN:
                            row = group * 16 + (lane // 8 % 2) * 8 + lane % 8
                            page, local = row // pg.FULL_ROWS, row % pg.FULL_ROWS
                            rows_here = Int32(pg.FULL_ROWS)
                            if valid == 768:
                                page, local = row // pg.ROWS_768, row % pg.ROWS_768
                                rows_here = Int32(pg.ROWS_768)
                            elif valid == 512:
                                page, local = row // pg.ROWS_512, row % pg.ROWS_512
                                rows_here = Int32(pg.ROWS_512)
                            if row >= pg.TILE_ROWS - pg.LAST_ROWS:
                                rows_here = Int32(pg.LAST_ROWS)
                            atom = (2 * k_partition + lane // 16 + row) % 8
                            start = local * 64 + atom * 8 - (k_partition % 4) * rows_here * 16
                            per_page, _ = self.down_page_shape(valid)
                            ap = ctx.page_ptr(7*bank,BFloat16) + page*per_page*valid + start
                            stride = rows_here * 16
                        elif ctx.opcode == OP_OPROJ or ctx.opcode == OP_LIN_OUT:
                            row = group*16 + lane%16
                            atom = (2*k_partition+lane//16+row)%8
                            start = (row%4)*64 + atom*8 - (k_partition%4)*64
                            ap = ctx.page_ptr(bank*7,BFloat16) + row//4 * 4 * valid + start
                            stride = Int32(64)
                        elif ctx.opcode == OP_UPGATE:
                            r = (lane // 8 % 2) * 8 + lane % 8
                            local_page = r // pg.FULL_ROWS
                            rows_here = Int32(pg.FULL_ROWS)
                            if local_page == pg.FULL_PAGES_PER_HALF:
                                rows_here = Int32(1)
                            atom = (2 * k_partition + lane // 16 + r) % 8
                            start = (r % pg.FULL_ROWS) * 64 + atom * 8 - (k_partition % 4) * rows_here * 16
                            ap = self.upgate_page(ctx, bank, group, local_page) + start
                            stride = rows_here * 16
                        if valid==K_BANK:
                            for step in cutlass.range_constexpr(K_BANK//(16*WARP_K_PARTITIONS)):
                                a0,a1,a2,a3=load_a(ap+(step*WARP_K_PARTITIONS+k_partition)*stride)
                                b0=Uint32(self.sm_words(bp+(step*WARP_K_PARTITIONS+k_partition)*16)[0])
                                b1=Uint32(self.sm_words(bp+(step*WARP_K_PARTITIONS+k_partition)*16+8)[0])
                                c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                        else:
                            for step in range((valid//16+WARP_K_PARTITIONS-1-k_partition)//WARP_K_PARTITIONS):
                                a0,a1,a2,a3=load_a(ap+(step*WARP_K_PARTITIONS+k_partition)*stride)
                                b0=Uint32(self.sm_words(bp+(step*WARP_K_PARTITIONS+k_partition)*16)[0])
                                b1=Uint32(self.sm_words(bp+(step*WARP_K_PARTITIONS+k_partition)*16+8)[0])
                                c0,c1,c2,c3=mma_16816(a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
                    cute.arch.sync_warp()
                    if warp==0:kv_mark(ctx,index,6)
                    if lane==0:
                        cute.arch.mbarrier_arrive(ctx.sem(S_FREE+bank))
                    if ctx.opcode == OP_DOWN:
                        if index + 3 == banks:
                            _, pages = self.down_page_shape(count - (banks - 1) * K_BANK)
                            if lane >= pages and lane < pg.LAST_FULL_PAGE:
                                ctx.finish_page(bank * pg.FULL_PAGES + lane, 1)
                        if index + 2 >= banks:
                            _, pages = self.down_page_shape(valid)
                            if lane < pages and lane < pg.LAST_FULL_PAGE:
                                ctx.finish_page(bank * pg.FULL_PAGES + lane, 1)
                        if index + 1 == banks and lane < 2:
                            ctx.finish_page(pg.LAST_FULL_PAGE + pg.FULL_PAGES * lane, 1)
                    elif index + 2 >= banks:
                        if ctx.opcode == OP_UPGATE:
                            if lane < 3:
                                ctx.finish_page(pg.FULL_PAGES * bank + pg.PAGES_PER_HALF * group + lane, 2)
                            if lane == 3:
                                ctx.finish_page(pg.FULL_PAGES * bank + pg.FULL_PAGES_PER_HALF, 1)
                        elif ctx.opcode == OP_OPROJ or ctx.opcode == OP_LIN_OUT:
                            if lane < 7:
                                ctx.finish_page(bank*7+lane,1)
                        elif lane < 4:
                            ctx.finish_page(bank * 8 + 4 * group + lane, 2)
                        if index + 1 == banks and lane < 2 and ctx.inst(W_REUSE_NORM) == 0:
                            arrivals = self.cfg.consumer_warps // ((rows // 16) * WARP_K_PARTITIONS)
                            ctx.finish_page(16 + lane, arrivals)
                    if warp==0 and index+2>=banks:
                        kv_mark(ctx,index,7)  # warp0 arrival only, not final release
                    index=index+1
                total0=total0+c0;total1=total1+c1;total2=total2+c2;total3=total3+c3
            if group*16<rows:
                # PTX m16n8k16: lane(group=g,thread=t) owns two adjacent
                # N columns, two rows separated by8. Only column zero represents a request in batch 1.
                if 2*t<BATCH:
                    out[((request_base+2*t)*QUARTERS+k_partition)*MAX_TILE_ROWS+group*16+g]=total0
                    out[((request_base+2*t)*QUARTERS+k_partition)*MAX_TILE_ROWS+group*16+g+8]=total2
        cute.arch.barrier(barrier_id=1,number_of_threads=512)
        if warp==0:
            if lane<rows:
                acc=out[lane]
                for part in cutlass.range_constexpr(1,WARP_K_PARTITIONS):
                    acc=acc+out[part*MAX_TILE_ROWS+lane]
                out[lane]=acc
            cute.arch.sync_warp()
        if warp<BATCH:
            self.sm_parallel_epilogue(ctx,model,out)
        cute.arch.sync_warp()
        mark(ctx,CONSUMER_MATH_END_BASE+warp)
        if lane==0 and warp==0:
            cute.arch.mbarrier_arrive(ctx.sem(S_DONE))

    @cute.jit
    def sm_parallel_epilogue(self,ctx,model,out):
        # All outputs are staged before the512-thread barrier above. Warp b
        # owns request b, so loads are contiguous in the request-major scratch.
        d=self.dims
        op,lane,b=ctx.opcode,ctx.lane,ctx.warp
        block=ctx.inst(W_START)
        rows=self.out_rows(ctx)
        for store_group in cutlass.range_constexpr(1):
            local=lane+32*store_group
            value=Float32(0.0)+out[b*MAX_TILE_ROWS+local]
            if op==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
                if local<BA_ROWS:
                    r=block*BA_ROWS+local
                    if r<d.linear_value_heads:
                        model.lin_ba[(b,0,r)]=round_bf16(value)
                    else:
                        model.lin_ba[(b,1,r-d.linear_value_heads)]=round_bf16(value)
            elif op==OP_LMHEAD:
                if local<rows:
                    model.logits[(b,block*OUT_ROWS[OP_LMHEAD]+local)]=round_bf16(value)
            elif op==OP_UPGATE:
                if local<rows:
                    g=round_bf16(value)
                    u=round_bf16(Float32(0.0)+out[b*MAX_TILE_ROWS+rows+local])
                    silu=round_bf16(g/(Float32(1.0)+cute.math.exp(-g)))
                    model.silu_out[(b,block*rows+local)]=(silu*u).to(BFloat16)
            elif local<rows:
                row=block*rows+local
                if op==OP_QKV:
                    model.qkv_out[(b,row)]=value.to(BFloat16)
                elif op==OP_LIN_IN:
                    if ctx.inst(W_CHUNK)==0:
                        projected = value.to(BFloat16)
                        model.lin_qkv[(b,row)] = projected
                        self.store_projected_conv(ctx, model, row, projected)
                    elif ctx.inst(W_CHUNK)==1:
                        model.lin_z[(b,row)]=value.to(BFloat16)
                elif op==OP_OPROJ or op==OP_LIN_OUT:
                    # A full-width row can publish its residual directly.
                    if ctx.inst(W_N_CHUNKS)==1:
                        model.hidden[(b,row)]=(model.hidden[b,row].to(Float32)+round_bf16(value)).to(BFloat16)
                    else:
                        model.mix_part[(b,ctx.inst(W_CHUNK),row)]=value
                else:
                    model.down_part[(b,ctx.inst(W_CHUNK),row)]=value
        cute.arch.sync_warp()
        if op==OP_DOWN or ((op==OP_OPROJ or op==OP_LIN_OUT) and ctx.inst(W_N_CHUNKS) > 1):
            if lane==0:cute.arch.mbarrier_arrive(ctx.sem(S_PARTIAL))
            cute.arch.mbarrier_wait(ctx.sem(S_LAST),0)
            flag=cute.make_tensor(ctx.scratch_ptr(Int32)+SCRATCH_RMS//4,cute.make_layout(1))
            if flag[0]==1:
                for store_group in cutlass.range_constexpr(1):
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
                        elif ctx.inst(W_N_CHUNKS) == LINEAR_OUTPUT_GROUPS:
                            parts = []
                            for chunk in cutlass.range_constexpr(LINEAR_OUTPUT_GROUPS):
                                parts.append(load_partial_cg((model.mix_part[(b,chunk,None)].iterator+row).toint()))
                            for chunk in cutlass.range_constexpr(LINEAR_OUTPUT_GROUPS):
                                acc = acc + parts[chunk]
                        elif ctx.inst(W_N_CHUNKS)==2:
                            left=load_partial_cg((model.mix_part[(b,0,None)].iterator+row).toint())
                            right=load_partial_cg((model.mix_part[(b,1,None)].iterator+row).toint())
                            acc=left+right
                        else:
                            mixed=[]
                            for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                mixed.append(load_partial_cg((model.mix_part[(b,chunk,None)].iterator+row).toint()))
                            for chunk in cutlass.range_constexpr(MIX_CHUNKS):
                                acc=acc+mixed[chunk]
                        model.hidden[(b,row)]=(model.hidden[b,row].to(Float32)+round_bf16(acc)).to(BFloat16)

    @cute.jit
    def matvec_storer(self,ctx,model):
        op,lane,block=ctx.opcode,ctx.lane,ctx.inst(W_START)
        # A six-head K768 tile fills bank zero once. Its successor can use
        # bank one while this tile's partial is still being computed.
        if op == OP_LIN_OUT and ctx.inst(W_N_CHUNKS) == LINEAR_OUTPUT_GROUPS:
            ctx.release_pages(7,14)
        if op==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
            ctx.release_pages(4,8)
            ctx.release_pages(12,16)
        if op == OP_DOWN:
            ctx.release_pages(pg.WEIGHT_END, NUM_PAGES)
        else:
            ctx.release_pages(SPARE_FIRST, NUM_PAGES)
        if self.is_input_projection(ctx) or ctx.opcode == OP_OPROJ or ctx.opcode == OP_LIN_OUT:
            ctx.release_pages(pg.WEIGHT_END, 16)
        if ctx.inst(W_REUSE_NORM) != 0:
            ctx.release_pages(16,18)
        last=Int32(0)
        if op==OP_DOWN or ((op==OP_OPROJ or op==OP_LIN_OUT) and ctx.inst(W_N_CHUNKS) > 1):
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
        if op==OP_DOWN or ((op==OP_OPROJ or op==OP_LIN_OUT) and ctx.inst(W_N_CHUNKS) > 1):
            if lane==0 and last==1:signal_tile(ctx,model.bar,block)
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
