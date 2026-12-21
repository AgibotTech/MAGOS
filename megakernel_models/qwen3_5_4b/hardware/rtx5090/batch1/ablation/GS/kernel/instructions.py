"""Qwen3.5-4B batch-one instruction ABI and fixed task geometry.

Dense BF16 rows retain checkpoint element order. Thirteen 6144-byte pages
hold a 2560-element activation, norm weights and an eight-row weight ring,
or the attention/conv/recurrent state of one instruction. Regular projections
use 32 output rows, beta/decay uses 16, and UpGate uses 24 or 32 channels.
O and linear-out use two contraction chunks. Down uses four.
Full attention has 32 fixed strided history partitions per KV head.
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header

# Shared matvec opcodes keep the Qwen3 dense numbering so traces stay readable.
OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN_PARTIAL = 1, 3, 4, 5, 6, 7
# Linear-attention path: input projections, the depthwise conv, the recurrent
# state update, and the gated-norm output projection.
OP_LIN_IN, OP_LIN_CONV, OP_LIN_STATE, OP_LIN_OUT = 8, 9, 10, 11

OP_NAMES = {OP_QKV: 'rms_qkv_gate', OP_OPROJ: 'o_proj_residual',
            OP_UPGATE: 'rms_upgate_silu', OP_DOWN: 'down_proj_residual',
            OP_LMHEAD: 'rms_lm_head', OP_ATTN_PARTIAL: 'attention_collective_partial',
            OP_LIN_IN: 'rms_linear_in_proj', OP_LIN_CONV: 'linear_causal_conv',
            OP_LIN_STATE: 'linear_delta_state', OP_LIN_OUT: 'linear_out_residual'}
MATVEC_OPS = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT)
LINEAR_OPS = (OP_LIN_IN, OP_LIN_CONV, OP_LIN_STATE, OP_LIN_OUT)

# Output rows per instruction and weight rows per output (UpGate: gate + up).
OUT_ROWS = {OP_QKV: 32, OP_OPROJ: 32, OP_UPGATE: 16, OP_DOWN: 32, OP_LMHEAD: 32,
            OP_LIN_IN: 32, OP_LIN_OUT: 32}
ROWS_PER_OUT = {OP_QKV: 1, OP_OPROJ: 1, OP_UPGATE: 2, OP_DOWN: 1, OP_LMHEAD: 1,
                OP_LIN_IN: 1, OP_LIN_OUT: 1}
RING_SLOTS = 4
ROWS_PER_SLOT = 2          # each slot holds two dense BF16 rows
RING_ROWS = RING_SLOTS * ROWS_PER_SLOT

# Logical pages: 0 input activation, 1 RMSNorm weights, 2..9 the four two-row
# ring slots, 10..12 spares released at storer start (the next instruction maps
# its first ring slots onto them).
NUM_PAGES = 13
PAGE_BYTES = 6144
SPARE_FIRST = 10

PARTITIONS = 32             # fixed across all supported contexts
BA_ROWS = 16               # contiguous rows in [in_proj_b; in_proj_a]
STATE_SPLITS = 4
CONV_ROWS = 64             # conv channels per OP_LIN_CONV task

# O/linear-out split 4096 columns into two 2048-element chunks; Down
# splits 9216 columns into four 2304-element chunks. Every chunk fits a page.
OPROJ_CHUNKS = 2
LIN_OUT_CHUNKS = 2

W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = W_HEAD = HEADER_WORDS + 1
W_END = W_PARTITION = HEADER_WORDS + 2
W_CHUNK = W_N_PARTITIONS = HEADER_WORDS + 3
W_RED_BASE = W_FINAL_SIGNAL = W_PUBLISH = HEADER_WORDS + 4
W_N_CHUNKS = HEADER_WORDS + 5


def ring_rows(op):
    return OUT_ROWS[op] * ROWS_PER_OUT[op]


def partial_stride(dims):
    """FP32 slot of one full-attention partition: G*D accumulators then G
    (max, sum) pairs, padded to 16 B."""
    return (dims.gqa * (dims.head_dim + 2) + 3) // 4 * 4


def partition_tokens(pos, partition):
    """Tokens of one full-attention partition, including the current token."""
    if pos < 0 or not 0 <= partition < PARTITIONS:
        raise ValueError('nonnegative position and partition outside the configured range required')
    return range(partition, pos + 1, PARTITIONS)


def check_geometry(dims):
    """Every tile must be complete; the ring holds dense BF16 rows."""
    if dims.hidden != 2560:
        raise ValueError('expected dense 2560-column BF16 checkpoint rows')
    if dims.head_dim != 256 or dims.gqa > 8:
        raise ValueError('full attention needs head_dim 256 and a GQA group that fits the warps')
    if dims.rotary_dim * 4 != dims.head_dim:
        raise ValueError('partial RoPE is expected to cover one quarter of each head')
    if 2 * dims.linear_value_heads % BA_ROWS or BA_ROWS % RING_ROWS:
        raise ValueError("beta/decay tasks must fill complete rows and ring rounds")
    for op, n in OUT_ROWS.items():
        if ring_rows(op) % RING_ROWS or n > 32:
            raise ValueError('ring rows must fill whole rounds; at most 32 outputs per task')
    if dims.qkv_dim % OUT_ROWS[OP_QKV] or dims.hidden % OUT_ROWS[OP_OPROJ]:
        raise ValueError('QKV and O tiles must divide their row counts')
    if dims.inter % OUT_ROWS[OP_UPGATE] or dims.down_chunk % OUT_ROWS[OP_UPGATE]:
        raise ValueError('UpGate tiles must not cross Down chunks')
    if dims.hidden % OUT_ROWS[OP_DOWN] or dims.vocab % OUT_ROWS[OP_LMHEAD]:
        raise ValueError('Down and LM tiles must divide their row counts')
    if dims.q_dim % (OPROJ_CHUNKS * 8 * 4) or dims.hidden * 2 < dims.q_dim // OPROJ_CHUNKS * 2:
        raise ValueError('o_proj chunks must fit a page in whole 16 B vectors per quarter')
    if dims.linear_value_dim % (LIN_OUT_CHUNKS * 8 * 4):
        raise ValueError('out_proj chunks must fit a page in whole 16 B vectors per quarter')
    if dims.down_chunk % (8 * 4) or 2 * dims.down_chunk > 2 * dims.hidden:
        raise ValueError('down chunks must fit a page in whole 16 B vectors per quarter')
    if dims.conv_dim % CONV_ROWS:
        raise ValueError('conv channels must divide into whole conv tasks')
    if dims.conv_dim % OUT_ROWS[OP_LIN_IN] or dims.linear_value_dim % OUT_ROWS[OP_LIN_IN]:
        raise ValueError('linear input projections must divide their row counts')
    if dims.linear_value_heads % dims.linear_key_heads:
        raise ValueError('value heads must be a whole multiple of key heads')


class CounterLayout:
    """Flat int32 counters of one decode step, each with one meaning/target.

    A layer contributes either the full-attention or the linear-attention
    counters, never both, so the layout follows `dims.layer_types`.
    """

    def __init__(self, dims):
        check_geometry(dims)
        self.dims = dims
        self.blocks_per_head = dims.head_dim // OUT_ROWS[OP_QKV]
        self.o_blocks = dims.hidden // OUT_ROWS[OP_OPROJ]
        # 33 x 32 + 52 x 24 channels fill the checkpoint's 2304-wide chunk.
        if dims.down_chunk != 2304:
            raise ValueError("the balanced MLP graph expects 2304 channels per Down chunk")
        self.upgate_blocks_per_chunk = 85
        self.down_blocks = dims.hidden // OUT_ROWS[OP_DOWN]
        self.qkv_blocks = dims.qkv_dim // OUT_ROWS[OP_QKV]
        self.lin_in_blocks = dims.conv_dim // OUT_ROWS[OP_LIN_IN]
        self.lin_z_blocks = dims.linear_value_dim // OUT_ROWS[OP_LIN_IN]
        self.ba_blocks = 2 * dims.linear_value_heads // BA_ROWS
        self.conv_blocks = dims.conv_dim // CONV_ROWS
        self.out_blocks = dims.hidden // OUT_ROWS[OP_LIN_OUT]
        self.names, self._base = [], {}
        full = [
            # q_proj emits a query and a gate head-group per query head, so the
            # fused row block spans 2*heads + 2*kv_heads head-sized groups.
            ('qkv_head', 2 * dims.heads + 2 * dims.kv_heads),  # target blocks_per_head
            ('attn', 1),                                   # target kv_heads
            ('oproj_reduce', self.o_blocks),               # arrive_last, OPROJ_CHUNKS
            ('oproj', 1),                                  # target o_blocks
            ('attn_partial', dims.kv_heads),               # arrive_last, PARTITIONS
        ]
        linear = [
            ('lin_in', self.conv_blocks),                                 # target lin_in_blocks
            ('lin_z', dims.linear_value_heads),                                  # one gate counter per value head
            ('lin_ba', 1),                                 # target 1 (one task)
            ('lin_conv', dims.linear_key_heads),                               # one convolution counter per key head
            ('state_arrival', dims.linear_value_heads),
            ('lin_state', 1),                              # target value heads
            ('lin_out_reduce', self.out_blocks),           # arrive_last, LIN_OUT_CHUNKS
            ('lin_out', 1),                                # target out_blocks
        ]
        shared = [
            ('upgate_chunk', dims.n_down_chunks),          # target upgate_blocks_per_chunk
            ('down_reduce', self.down_blocks),             # arrive_last, n_down_chunks
            ('down', 1),                                   # target down_blocks
        ]
        for layer, kind in enumerate(dims.layer_types):
            per_layer = (full if layer in set(dims.full_layers) else linear) + shared
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f'L{layer}.{purpose}[{i}]' if n > 1 else f'L{layer}.{purpose}'
                               for i in range(n)]

    @property
    def size(self):
        return len(self.names)

    def base(self, layer, purpose):
        return self._base[(layer, purpose)]

    def name(self, index):
        return self.names[index]


@dataclass(kw_only=True)
class MkInst:
    waits: tuple = ()
    signal: Signal | None = None
    opcode = 0

    def payload(self):
        raise NotImplementedError

    def encode(self):
        from Megatemplate.instruction import Instruction
        return Instruction(self.opcode, (*header(self.waits, self.signal), *self.payload()))


@dataclass(kw_only=True)
class Matvec(MkInst):
    """One output tile; `start` is the tile index in this opcode's tile size."""
    layer: int
    start: int
    chunk: int = 0
    reduce_base: int = 0
    n_chunks: int = 0

    @property
    def end(self):
        return self.start + 1

    def payload(self):
        return (self.layer, self.start, self.end, self.chunk, self.reduce_base, self.n_chunks)


@dataclass(kw_only=True)
class RmsQkvGate(Matvec):
    """hidden -> input RMSNorm -> fused [q; gate; k; v] rows -> qkv_out (bf16)."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class OProjResidual(Matvec):
    """hidden[rows] = bf16(hidden[rows] + bf16(o_proj(gated attn_out)[rows]))."""
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class RmsUpGateSilu(Matvec):
    """post-attention RMSNorm -> bf16(silu(gate) * up) -> silu_out[rows]."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class DownProjResidual(Matvec):
    """FP32 partial of one down chunk; the last of n_chunks arrivals of a tile
    (counter reduce_base + block) sums chunks in order and updates hidden."""
    opcode = OP_DOWN


@dataclass(kw_only=True)
class RmsLmHead(Matvec):
    """final RMSNorm -> lm_head rows -> logits (FP32 final dot products)."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class RmsLinearIn(Matvec):
    """input RMSNorm -> in_proj_qkv / in_proj_z / in_proj_b / in_proj_a rows.

    `chunk` selects which projection this tile belongs to: 0 is the fused
    [q; k; v] conv input, 1 is the gate z, 2 is the per-head b and a scalars
    (in_proj_b and in_proj_a, one row per value head each). Chunk 2 is a single
    task per layer: 64 dense rows of 2560 columns.
    """
    opcode = OP_LIN_IN


@dataclass(kw_only=True)
class LinearConv(MkInst):
    """Width-4 causal depthwise conv over CONV_ROWS channels of [q; k; v].

    Reads the layer's conv window (the previous conv_kernel-1 tokens) and this
    token's projection, writes the activated channel values and advances the
    window.
    """
    opcode = OP_LIN_CONV
    layer: int
    start: int

    @property
    def end(self):
        return self.start + 1

    def payload(self):
        return (self.layer, self.start, self.end)


@dataclass(kw_only=True)
class LinearState(MkInst):
    """Gated delta rule for one value head: a [k_dim, v_dim] state update.

    S <- S * exp(g); delta = (v - S^T k) * beta; S <- S + k (x) delta;
    out = S^T q. Independent per head, so the 32 value heads of a layer are 32 tasks.
    """
    opcode = OP_LIN_STATE
    layer: int
    head: int
    stripe: int
    publish: int

    # The last-arriver protocol uses the header counter directly.
    start = 0
    end = 1

    def payload(self):
        if self.head < 0 or self.publish < 0:
            raise ValueError('nonnegative head and publication counter required')
        return (self.layer, self.head, self.head + 1, self.stripe, self.publish)


@dataclass(kw_only=True)
class LinearOutResidual(Matvec):
    """gated RMSNorm(core_attn_out, z) -> out_proj rows -> hidden += rows."""
    opcode = OP_LIN_OUT


@dataclass(kw_only=True)
class AttnPartial(MkInst):
    """One strided partition of one full-attention KV head; last arriver merges."""
    opcode = OP_ATTN_PARTIAL
    layer: int
    kv_head: int
    partition: int
    final_signal: int

    def payload(self):
        if not 0 <= self.partition < PARTITIONS or self.final_signal < 0:
            raise ValueError('partition outside the configured range and a final publication counter required')
        return self.layer, self.kv_head, self.partition, PARTITIONS, self.final_signal


def describe(layout, words):
    """Readable payload and waits of one encoded instruction."""
    from Megatemplate.instruction import parse_header
    op, layer = words[0], words[W_LAYER]
    if op == OP_ATTN_PARTIAL:
        body = f'L{layer} kv_head {words[W_KV_HEAD]} partition {words[W_PARTITION]}'
    elif op == OP_LIN_STATE:
        body = f'{OP_NAMES[op]} L{layer} head {words[W_HEAD]}'
    else:
        body = f'{OP_NAMES[op]} L{layer} tile {words[W_START]}'
        if op in (OP_DOWN, OP_LIN_IN):
            body += f' chunk {words[W_CHUNK]}'
    waits, _ = parse_header(words)
    return body + ''.join(f' · waits {layout.name(w.first)} x{w.count} >= {w.target}' for w in waits)
