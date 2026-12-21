"""H100 batch-1 operator dispatch and shared-page handoff."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from .. import page_layout as pages
from ..instructions import W_CHUNK, W_START, WARP_K_PARTITIONS
from ..instructions import (
    NORM_CACHE_PAGE,
    BATCH, BA_ROWS, CONV_ROWS, NUM_PAGES as PAGES, OP_ATTN_PARTIAL, OP_DOWN, OP_LIN_STATE, OP_OPROJ, OP_QKV, OP_UPGATE, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT,
    OUT_ROWS, PARTITIONS, STATE_FIRST, STATE_PAGES, STATE_PITCH, STATE_ROWS_PER_PAGE, partial_stride, check_geometry,
)
from .input_projection import InputProjectionRoles
from .shared_norm import SharedNormRoles
from .matvec import MatvecRoles
from .linear import LinearRoles
from .attention import AttentionRoles
from .events import (
    QKV_CONV_SEM, SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL,
    KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1, MERGE_DECISION, MERGE_INPUT,
    ATTN_SEMAPHORES, MV_SEMAPHORES, LIN_SEMAPHORES, SCRATCH_OUT, SCRATCH_RMS,
    SCRATCH_RESIDUAL, SCRATCH_LIN, MAX_TILE_ROWS, MAX_RESIDUAL_ROWS,
    NUM_PAGES,
)


class RoleOps(InputProjectionRoles, SharedNormRoles, MatvecRoles, LinearRoles, AttentionRoles):
    # (4 * 104 + 64) / 5 = 96 registers per thread across the five warpgroups.
    warpgroup_registers = (104, 64)

    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        check_geometry(dims)
        assert cfg.consumer_warps == 16 and cfg.num_pages == PAGES
        assert cfg.page_bytes == pages.PAGE_BYTES  # packed weight stripes span adjacent physical pages
        assert dims.hidden * 2 == 10240
        assert cfg.max_dynamic_semaphores >= max(ATTN_SEMAPHORES, MV_SEMAPHORES, LIN_SEMAPHORES)
        # Scratch: every family must fit, and the regions of one family must not
        # overlap. A silent overrun here corrupts the next slot's instruction
        # words, which shows up as a hang rather than a wrong number.
        assert SCRATCH_OUT + MAX_TILE_ROWS * BATCH * 4 <= SCRATCH_RMS
        assert SCRATCH_RMS + cfg.consumer_warps * BATCH * 4 <= SCRATCH_RESIDUAL
        assert SCRATCH_RESIDUAL + 2 * MAX_RESIDUAL_ROWS * BATCH <= SCRATCH_LIN
        # Only O, Down and out_proj stage residual rows.
        assert max(OUT_ROWS[op] for op in (OP_OPROJ, OP_DOWN, OP_LIN_OUT)) <= MAX_RESIDUAL_ROWS
        assert SCRATCH_LIN + 2 * dims.linear_value_head_dim * 4 <= cfg.scratch_bytes
        assert SCRATCH_LIN + 2 * CONV_ROWS * dims.conv_kernel * 2 <= cfg.scratch_bytes
        # Attention stages G*D fp32 of Q from offset 0, then 2 stats per warp,
        # and keeps a winner flag in the last word.
        assert (dims.gqa * dims.head_dim + 2 * cfg.consumer_warps) * 4 + 4 <= cfg.scratch_bytes
        # Every matvec tile must fit the accumulator block.
        assert max(OUT_ROWS.values()) <= MAX_TILE_ROWS
        assert BA_ROWS <= MAX_TILE_ROWS and 2 * dims.linear_value_heads % BA_ROWS == 0
        # Delta rule: one warp per 8 value columns, one lane per 4 key rows.
        assert dims.linear_value_head_dim % cfg.consumer_warps == 0
        assert dims.linear_key_head_dim % 32 == 0
        assert 2*(2*dims.linear_key_head_dim+dims.linear_value_head_dim)*(1+2*dims.conv_kernel) <= cfg.page_bytes
        # The full-attention collective merges partials in place from pages 0..n.
        assert PARTITIONS * partial_stride(dims) * 4 <= (NUM_PAGES - 1) * cfg.page_bytes
        # A KV bank page holds KV_TOKENS rows of head_dim BF16. At head_dim 256
        # the dense backends' 32 tokens would need 16 KB against a 10 KB page
        # and overflow into the next bank, which only shows up once the history
        # of one partition exceeds a chunk.
        from .attention import KV_TOKENS
        assert KV_TOKENS * dims.head_dim * 2 <= cfg.page_bytes
        assert KV_TOKENS % (cfg.consumer_warps // dims.gqa) == 0
        self.init_attention()
        assert all(row == layer // 4 for row, layer in enumerate(dims.full_layers))
        assert all(row == layer - layer // 4 for row, layer in enumerate(dims.linear_layers))
        assert STATE_ROWS_PER_PAGE * STATE_PITCH * 4 <= cfg.page_bytes
        self.state_pages = -(-dims.linear_key_head_dim // STATE_ROWS_PER_PAGE)
        from ..instructions import KV_REDUCE_K
        assert dims.hidden == 5120 and KV_REDUCE_K == 1728
        assert dims.linear_key_head_dim == dims.linear_value_head_dim == 128
        assert self.state_pages == STATE_PAGES
        assert STATE_FIRST + self.state_pages <= PAGES
        # The state is read/written through per-page views (linear.state_read),
        # because pid_order permutes the pages: a flat view anchored at page 1
        # would read whatever physical page follows it.
        assert self.state_pages * cfg.page_bytes >= (
            dims.linear_key_head_dim * dims.linear_value_head_dim * 4)

    @cute.jit
    def full_slot(self, layer):
        return layer // 4

    @cute.jit
    def linear_slot(self, layer):
        return layer - layer // 4

    @cute.jit
    def mlp_row(self, layer):
        return layer % 16

    @cute.jit
    def mlp_is_group(self, layer, group: cutlass.Constexpr):
        return layer // 16 == group

    @cute.jit
    def lin_qkv_row(self, layer):
        return (layer - layer // 4) % 24

    @cute.jit
    def lin_qkv_is_group(self, layer, group: cutlass.Constexpr):
        return (layer - layer // 4) // 24 == group

    @cute.jit
    def fixed_page_id(self, ctx, model, lid):
        # Two contiguous seven-page windows allow a 64 KiB transfer to span
        # page boundaries. Alternate them between consecutive instructions.
        fixed = Int32(-1)
        op = ctx.opcode
        if op == OP_LMHEAD or (op == OP_QKV and ctx.inst(W_START) * OUT_ROWS[OP_QKV] < self.dims.q_gate_dim) or op == OP_OPROJ or op == OP_LIN_OUT or op == OP_UPGATE or op == OP_DOWN or (op == OP_LIN_IN and ctx.inst(W_CHUNK) < 2):
            fixed = Int32(lid)
            if lid < pages.WEIGHT_END:
                fixed = (lid + pages.FULL_PAGES * (ctx.q & 1)) % pages.WEIGHT_END
        return fixed

    @cute.jit
    def acquire_rank(self, ctx, model, lid):
        """Match a new logical use to the previous instruction's release order."""
        rank = Int32(lid)
        if ctx.opcode == OP_DOWN:
            # Both activation suffixes are needed by every math warp.
            if lid == pages.LAST_FULL_PAGE:
                rank = Int32(0)
            elif lid == pages.FULL_PAGES + pages.LAST_FULL_PAGE:
                rank = Int32(1)
            elif lid < pages.LAST_FULL_PAGE:
                rank = lid + 2
            elif lid < pages.FULL_PAGES + pages.LAST_FULL_PAGE:
                rank = lid + 1
        elif ctx.opcode == OP_UPGATE:
            if lid == 16 or lid == 17:
                rank = lid - 9
            elif lid >= 7 and lid < 16:
                rank = lid + 2
        return rank

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Give the successor unused pages or the first weight bank to retire."""
        lid=Int32(rank)
        if ctx.opcode==OP_LIN_STATE:
            lid = (rank + STATE_PAGES) % NORM_CACHE_PAGE
        elif ctx.opcode == OP_DOWN:
            if rank < 6:
                lid = 14 + rank
            elif rank < 12:
                lid = rank - 6
            elif rank < 18:
                lid = 7 + rank - 12
            elif rank < 20:
                lid = 6 + 7 * (rank - 18)
        elif ctx.opcode == OP_UPGATE:
            if rank < 4:
                lid = 14 + rank
                if rank >= 2:
                    lid = 16 + rank
            elif rank < 11:
                lid = 7 + rank - 4
            elif rank < 18:
                lid = rank - 11
            elif rank < 20:
                lid = rank - 2
        elif ctx.opcode!=OP_ATTN_PARTIAL:
            _,_,_,_,_,banks=self.sm_geometry(ctx)
            if banks%2==1 and rank<16: lid=(rank+8)%16
            # Next tile can fill its activations on the previous spare pages.
            if rank >= 16 and rank < 20:
                lid = 16 + (rank - 16 + 2) % 4
        if rank==NORM_CACHE_PAGE:
            lid=Int32(NORM_CACHE_PAGE)
        return lid

    @cute.jit
    def init_semaphores_parallel(self,ctx,model):
        op,lane=ctx.opcode,ctx.lane
        count=Int32(12)
        arrivals=Int32(1)
        if op==OP_LIN_STATE:
            count=Int32(3)
            if lane==2: arrivals=Int32(16)
        elif op==OP_ATTN_PARTIAL:
            if lane==SEM_NORM: arrivals=Int32(self.dims.gqa+1)
            elif lane==SEM_DONE or lane==SEM_PARTIAL or lane==KV_FREE0 or lane==KV_FREE1: arrivals=Int32(16)
        else:
            count=Int32(8)
            if op == OP_LIN_IN and ctx.inst(W_CHUNK) == 0:
                count = Int32(QKV_CONV_SEM + 1)
            if lane==2 or lane==3:
                arrivals=Int32(16)
                if op==OP_LIN_IN and ctx.inst(W_CHUNK)==2:
                    arrivals=Int32(WARP_K_PARTITIONS)
        if lane<count: cute.arch.mbarrier_init(ctx.sem(lane),arrivals)
        return count

    @cute.jit
    def init_semaphores(self, ctx, model):
        count = Int32(0)
        if ctx.opcode == OP_ATTN_PARTIAL:
            cw = self.cfg.consumer_warps
            cute.arch.mbarrier_init(ctx.sem(SEM_INPUT), 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_WEIGHT), 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_OUTPUT_READY), 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_NORM), self.dims.gqa + 1)
            cute.arch.mbarrier_init(ctx.sem(SEM_DONE), cw)
            cute.arch.mbarrier_init(ctx.sem(SEM_PARTIAL), cw)
            cute.arch.mbarrier_init(ctx.sem(KV_FULL0), 1)
            cute.arch.mbarrier_init(ctx.sem(KV_FULL1), 1)
            cute.arch.mbarrier_init(ctx.sem(KV_FREE0), cw)
            cute.arch.mbarrier_init(ctx.sem(KV_FREE1), cw)
            cute.arch.mbarrier_init(ctx.sem(MERGE_DECISION), 1)
            cute.arch.mbarrier_init(ctx.sem(MERGE_INPUT), 1)
            count = Int32(ATTN_SEMAPHORES)
        elif ctx.opcode == OP_LIN_STATE:
            count = self.linear_init(ctx)
        else:
            count = self.matvec_init(ctx)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_dependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_dependent_loader(ctx, model)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_nondependent_loader(ctx, model)
        else:
            if ctx.opcode == OP_LIN_IN and ctx.inst(W_CHUNK) < 2:
                self.linear_input_weight_loader(ctx, model)
            elif ctx.opcode == OP_DOWN:
                self.down_window_loader(ctx,model)
            elif ctx.opcode == OP_OPROJ or ctx.opcode == OP_LIN_OUT:
                self.output_window_loader(ctx,model)
            elif ctx.opcode == OP_UPGATE or ctx.opcode == OP_LMHEAD or (ctx.opcode == OP_QKV and ctx.inst(W_START)*32 < self.dims.q_gate_dim):
                self.projection_window_loader(ctx,model)
            else:
                self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_consumer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_consumer(ctx, model)
        else:
            if self.is_input_projection(ctx):
                self.input_projection_consumer(ctx, model)
            else:
                self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_storer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)
