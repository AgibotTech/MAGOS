"""H100 batch-16 operator dispatch and shared-page handoff."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from ..instructions import (
    OP_NORM, W_QUEUE_LENGTH,
    BATCH, BA_ROWS, CONV_ROWS, NUM_PAGES as PAGES, OP_ATTN_PARTIAL, OP_DOWN, OP_LIN_CONV,
    OP_LIN_STATE, OP_OPROJ, OP_LIN_OUT,
    OUT_ROWS, PARTITIONS, STATE_FIRST, STATE_PAGES, STATE_PITCH, STATE_ROWS_PER_PAGE, partial_stride, check_geometry,
)
from .shared_norm import SharedNormRoles
from .matvec import MatvecRoles
from .linear import LinearRoles
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL,
    KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1, MERGE_DECISION, MERGE_INPUT,
    ATTN_SEMAPHORES, MV_SEMAPHORES, LIN_SEMAPHORES, SCRATCH_OUT, SCRATCH_RMS,
    SCRATCH_RESIDUAL, SCRATCH_LIN, MAX_TILE_ROWS, MAX_RESIDUAL_ROWS,
    NUM_PAGES,
)


class RoleOps(SharedNormRoles, MatvecRoles, LinearRoles, AttentionRoles):
    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        check_geometry(dims)
        from ..instructions import OPROJ_CHUNKS, LIN_OUT_CHUNKS
        assert OPROJ_CHUNKS == LIN_OUT_CHUNKS == 1
        assert cfg.consumer_warps == 16 and cfg.num_pages == PAGES
        assert cfg.page_bytes % 16 == 0  # bulk_g2s destinations
        assert cfg.page_bytes >= max(16 * 512 * 2, dims.hidden * 2)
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
        from .attention import KV_TOKENS
        from ..instructions import STATE_HEADS_PER_BANK
        from .raw_loader import K_BANK
        assert K_BANK == STATE_HEADS_PER_BANK * dims.linear_value_head_dim
        assert dims.gqa * dims.head_dim == 3 * K_BANK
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
    def queue_length(self, instructions, worker, width):
        length = Int32(width)
        if width > 0:
            marker = instructions[worker, 0, W_QUEUE_LENGTH]
            if marker < 0:
                length = -1 - marker
        return length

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
    def release_lid(self, ctx, model, rank):
        """Return the five spare state pages before its input and four state pages."""
        lid=Int32(rank)
        if ctx.opcode==OP_LIN_STATE:
            lid=rank+5
            if lid>=PAGES:lid=lid-PAGES
        return Int32(lid)

    @cute.jit
    def init_semaphores(self, ctx, model):
        count = Int32(0)
        if ctx.opcode == OP_NORM:
            count = self.norm_init(ctx)
        elif ctx.opcode == OP_ATTN_PARTIAL:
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
        elif ctx.opcode == OP_LIN_CONV or ctx.opcode == OP_LIN_STATE:
            count = self.linear_init(ctx)
        else:
            count = self.matvec_init(ctx)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_NORM:
            self.norm_dependent_loader(ctx,model)
        elif ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_dependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_dependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_dependent_loader(ctx, model)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_NORM:
            self.norm_nondependent_loader(ctx,model)
        elif ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_nondependent_loader(ctx, model)
        else:
            self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_NORM:
            self.norm_consumer(ctx,model)
        elif ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_consumer(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_consumer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_consumer(ctx, model)
        else:
            self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_NORM:
            self.norm_storer(ctx,model)
        elif ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_storer(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_storer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)
