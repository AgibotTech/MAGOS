"""Five explicit VM roles for dense matvec, full and linear attention.

Logical page IDs hand off identically between the two instruction slots.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from megakernel_models.qwen3_5_4b.config import FULL
from ..instructions import (
    OP_ATTN_MERGE, STATE_SHARDS, CONV_ROWS, OP_ATTN_PARTIAL, OP_LIN_CONV, OP_LIN_STATE, OP_QKV, OP_UPGATE,
    OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT, OUT_ROWS, PARTITIONS, partial_stride,
    check_geometry,
)
from .matvec import MatvecRoles, ROW_BYTES
from .linear import LinearRoles
from .attention import AttentionRoles
from .events import (
    SEM_INPUT, SEM_WEIGHT, SEM_OUTPUT_READY, SEM_NORM, SEM_DONE, SEM_PARTIAL,
    KV_FULL0, KV_FULL1, KV_FREE0, KV_FREE1, MERGE_DECISION, MERGE_INPUT,
    ATTN_SEMAPHORES, MV_SEMAPHORES, LIN_SEMAPHORES, SCRATCH_OUT, SCRATCH_RMS,
    SCRATCH_RESIDUAL, SCRATCH_LIN, MAX_TILE_ROWS, NUM_PAGES, SPARE_FIRST,
)


class RoleOps(MatvecRoles, LinearRoles, AttentionRoles):
    def __init__(self, cfg, dims):
        self.cfg, self.dims = cfg, dims
        check_geometry(dims)
        assert cfg.consumer_warps == 16 and cfg.num_pages == NUM_PAGES
        assert ROW_BYTES == 2 * dims.hidden and cfg.page_bytes >= ROW_BYTES
        assert cfg.max_dynamic_semaphores >= max(ATTN_SEMAPHORES, MV_SEMAPHORES, LIN_SEMAPHORES)
        # Scratch: every family must fit, and the regions of one family must not
        # overlap. A silent overrun here corrupts the next slot's instruction
        # words, which shows up as a hang rather than a wrong number.
        assert SCRATCH_OUT + 4 * MAX_TILE_ROWS * 4 <= SCRATCH_RMS
        assert SCRATCH_RMS + cfg.consumer_warps * 4 <= SCRATCH_RESIDUAL
        assert SCRATCH_RESIDUAL + 2 * max(OUT_ROWS.values()) <= SCRATCH_LIN
        assert SCRATCH_LIN + 2 * dims.linear_value_head_dim * 4 <= cfg.scratch_bytes
        assert SCRATCH_LIN + 2 * CONV_ROWS * dims.conv_kernel * 2 <= cfg.scratch_bytes
        # Attention stages G*D fp32 of Q from offset 0, then 2 stats per warp,
        # and keeps a winner flag in the last word.
        assert (dims.gqa * dims.head_dim + 2 * cfg.consumer_warps) * 4 + 4 <= cfg.scratch_bytes
        # Every matvec tile must fit the accumulator block.
        assert max(OUT_ROWS.values()) <= MAX_TILE_ROWS
        assert 2 * dims.linear_value_heads <= MAX_TILE_ROWS
        # Delta rule: one warp per 8 value columns, one lane per 4 key rows.
        assert dims.linear_value_head_dim % (cfg.consumer_warps * STATE_SHARDS) == 0
        assert dims.linear_key_head_dim % 32 == 0
        # The full-attention collective merges partials in place from pages 0..n.
        assert PARTITIONS > 0
        # A KV bank page holds KV_TOKENS rows of head_dim BF16. At head_dim 256
        # the dense backends' 32 tokens would need 16 KB against a 10 KB page
        # and overflow into the next bank, which only shows up once the history
        # of one partition exceeds a chunk.
        from .attention import KV_TOKENS
        assert KV_TOKENS * dims.head_dim * 2 <= cfg.page_bytes
        assert KV_TOKENS % (cfg.consumer_warps // dims.gqa) == 0
        # Python-side, so the layer tables are built once per compile.
        self._full = {layer: i for i, layer in enumerate(dims.full_layers)}
        self._linear = {layer: i for i, layer in enumerate(dims.linear_layers)}
        from .. import buffers as buf
        self._mlp = {layer: buf.mlp_group(dims, layer) for layer in range(dims.layers)}
        self._lin_qkv = {layer: buf.linear_group(dims, layer) for layer in dims.linear_layers}
        self.state_pages = -(-(dims.linear_key_head_dim * (dims.linear_value_head_dim // STATE_SHARDS) * 4)
                             // cfg.page_bytes)
        assert 1 + self.state_pages < NUM_PAGES
        # The state is read/written through per-page views (linear.state_read),
        # because pid_order permutes the pages: a flat view anchored at page 1
        # would read whatever physical page follows it.
        assert self.state_pages * cfg.page_bytes >= (
            dims.linear_key_head_dim * (dims.linear_value_head_dim // STATE_SHARDS) * 4)

    # ---- layer -> stack row (compile-time tables, selected by a dynamic layer) ---- #
    @cute.jit
    def full_slot(self, layer):
        slot = Int32(0)
        for model_layer, row in self._full.items():
            if layer == model_layer:
                slot = Int32(row)
        return slot

    @cute.jit
    def linear_slot(self, layer):
        slot = Int32(0)
        for model_layer, row in self._linear.items():
            if layer == model_layer:
                slot = Int32(row)
        return slot

    @cute.jit
    def mlp_row(self, layer):
        """Row of `layer` inside its MLP group (the group is chosen by branch)."""
        row = Int32(0)
        for model_layer, (_, r) in self._mlp.items():
            if layer == model_layer:
                row = Int32(r)
        return row

    @cute.jit
    def mlp_is_group(self, layer, group: cutlass.Constexpr):
        """True when `layer` lives in MLP stack group `group`."""
        hit = cutlass.Boolean(False)
        for model_layer, (g, _) in self._mlp.items():
            if cutlass.const_expr(g == group):
                if layer == model_layer:
                    hit = cutlass.Boolean(True)
        return hit

    @cute.jit
    def lin_qkv_row(self, layer):
        row = Int32(0)
        for model_layer, (_, r) in self._lin_qkv.items():
            if layer == model_layer:
                row = Int32(r)
        return row

    @cute.jit
    def lin_qkv_is_group(self, layer, group: cutlass.Constexpr):
        hit = cutlass.Boolean(False)
        for model_layer, (g, _) in self._lin_qkv.items():
            if cutlass.const_expr(g == group):
                if layer == model_layer:
                    hit = cutlass.Boolean(True)
        return hit

    @cute.jit
    def release_lid(self, ctx, model, rank):
        """Identity page handoff for the initial 13-page implementation."""
        return Int32(rank)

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
        elif ctx.opcode == OP_ATTN_MERGE:
            cute.arch.mbarrier_init(ctx.sem(0), 1)
            cute.arch.mbarrier_init(ctx.sem(1), self.cfg.consumer_warps)
            count = Int32(2)
        elif ctx.opcode == OP_LIN_CONV or ctx.opcode == OP_LIN_STATE:
            count = self.linear_init(ctx)
        else:
            count = self.matvec_init(ctx)
        return count

    @cute.jit
    def dependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_dependent_loader(ctx, model)
        elif ctx.opcode == OP_ATTN_MERGE:
            self.query_merge_dependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_dependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_dependent_loader(ctx, model)
        else:
            self.matvec_dependent_loader(ctx, model)

    @cute.jit
    def nondependent_loader(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_nondependent_loader(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_nondependent_loader(ctx, model)
        elif ctx.opcode != OP_ATTN_MERGE:
            self.matvec_nondependent_loader(ctx, model)

    @cute.jit
    def consumer(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_consumer(ctx, model)
        elif ctx.opcode == OP_ATTN_MERGE:
            self.query_merge_consumer(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_consumer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_consumer(ctx, model)
        else:
            self.matvec_consumer(ctx, model)

    @cute.jit
    def storer(self, ctx, model):
        if ctx.opcode == OP_ATTN_PARTIAL:
            self.split_partial_storer(ctx, model)
        elif ctx.opcode == OP_ATTN_MERGE:
            self.query_merge_storer(ctx, model)
        elif ctx.opcode == OP_LIN_CONV:
            self.conv_storer(ctx, model)
        elif ctx.opcode == OP_LIN_STATE:
            self.state_storer(ctx, model)
        else:
            self.matvec_storer(ctx, model)
