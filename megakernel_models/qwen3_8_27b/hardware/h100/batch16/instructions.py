"""Qwen BF16 H100 batch-16 decode instruction ABI.

Each request has one RMS task per boundary. M64/K512 projections share
weights across the requests. Two four-page weight banks and two activation
pages overlap successive transfers. Linear state uses pages 1–4 and full
attention uses pages 0–7 for history, 8 for the current token and 9 for Q.
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header

# A negative value in word 31 of row zero encodes -(queue length + 1).
# Zero preserves the full-width execution of previously encoded tensors.
W_QUEUE_LENGTH = 31

# Shared matvec opcodes keep the Qwen3 dense numbering so traces stay readable.
OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN_PARTIAL = 1, 3, 4, 5, 6, 7
# Linear-attention path: input projections, the depthwise conv, the recurrent
# state update, and the gated-norm output projection.
OP_LIN_IN, OP_LIN_CONV, OP_LIN_STATE, OP_LIN_OUT = 8, 9, 10, 11

OP_NORM = 12
OP_NAMES = {OP_NORM: 'shared_rms_norm',OP_QKV: 'rms_qkv_gate', OP_OPROJ: 'o_proj_residual',
            OP_UPGATE: 'rms_upgate_silu', OP_DOWN: 'down_proj_residual',
            OP_LMHEAD: 'rms_lm_head', OP_ATTN_PARTIAL: 'attention_collective_partial',
            OP_LIN_IN: 'rms_linear_in_proj', OP_LIN_CONV: 'linear_causal_conv',
            OP_LIN_STATE: 'linear_delta_state', OP_LIN_OUT: 'linear_out_residual'}
MATVEC_OPS = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_LIN_IN, OP_LIN_OUT)
LINEAR_OPS = (OP_LIN_IN, OP_LIN_CONV, OP_LIN_STATE, OP_LIN_OUT)

# Output rows per instruction and weight rows per output (UpGate: gate + up).
# 16-row MLP tiles, measured: widening UpGate and Down to 32 cuts 28% of the
# tasks and 48% of the edges but is 2.6% SLOWER at every context (searchwork
# log, 2026-11-10). A 64-row UpGate holds its four ring slots for eight rounds
# instead of four, so `release_lid` hands the next instruction its spare pages
# later and the two instruction slots overlap less. Task count is not the cost.
OUT_ROWS = {OP_QKV: 64, OP_OPROJ: 64, OP_UPGATE: 32, OP_DOWN: 64, OP_LMHEAD: 64,
            OP_LIN_IN: 64, OP_LIN_OUT: 64}
ROWS_PER_OUT = {OP_QKV: 1, OP_OPROJ: 1, OP_UPGATE: 2, OP_DOWN: 1, OP_LMHEAD: 1,
                OP_LIN_IN: 1, OP_LIN_OUT: 1}
RING_SLOTS = 4
ROWS_PER_SLOT = 2          # each slot holds two whole 10 KB rows
RING_ROWS = RING_SLOTS * ROWS_PER_SLOT

# Requests decoded together; GMEM input, history and state are request-private.
BATCH = 16

# Two banks of four M16 weight pages and one activation page each.
# Historical attention pages hold 16 adjacent K/V pairs, padded once per token.
WEIGHT_STRIPE_K = 64
STATE_HEADS_PER_BANK = 4
KV_PAGE_TOKENS = 16
KV_PAIR_PITCH = 520  # BF16 elements: 256 K, 256 V, 8 padding
PAGE_BYTES = KV_PAGE_TOKENS * KV_PAIR_PITCH * 2
NUM_PAGES = 10
RMS_PAGE = 1
RING_FIRST = 2
SPARE_FIRST = 10
# Each delta-rule instruction holds one request/head's fp32 state in pages1..4
# and its Q/K/V inputs in page0. The next phased instruction reuses these
# logical pages only after storer release; request identity is in GMEM offsets.
STATE_PITCH = 128
STATE_ROWS_PER_PAGE = 32
STATE_FIRST = 1
STATE_PAGES = 4                             # 128 x 128 fp32 = 64 KB

PARTITIONS = 2             # one reverse64 Flash task per request/KV head
CONV_ROWS = 64             # conv channels per OP_LIN_CONV task

# Arithmetic partitions match the observed single-row HF GEMM reductions.
# Streamed K512 banks can cover full5120/6144 contractions without a whole-row
# shared allocation. Down uses5 ordered3520/tail chunks; QKV K/V and A/B
# use1728/1728/1664 inside a task. These counts are numerical, not page limits.
OPROJ_CHUNKS = 1
LIN_OUT_CHUNKS = 1
DOWN_K = 5888
DOWN_CHUNKS = 3
KV_REDUCE_K = 1728
BA_ROWS = 16
BA_BLOCKS = 6

W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = W_HEAD = HEADER_WORDS + 1
W_END = W_PARTITION = HEADER_WORDS + 2
W_CHUNK = W_REQUEST = HEADER_WORDS + 3
W_RED_BASE = W_N_PARTITIONS = W_PUBLISH = HEADER_WORDS + 4
W_N_CHUNKS = W_FINAL_SIGNAL = W_CONV_REDUCE = HEADER_WORDS + 5

# Per-request payload conventions. These three opcodes split by request (each
# request owns its history, conv window and recurrent state) and carry the
# request index in W_REQUEST -- the word the matvec opcodes use for the chunk:
#   attention: 13 layer, 14 kv_head, 15 partition, 16 request, 17 partitions,
#              18 final_signal
#   conv:      13 layer, 14 block, 15 block+1, 16 request
#   state:     13 layer, 14 head, 15 head+1, 16 request, 17 publish
REQ_CONV = REQ_STATE = REQ_ATTN = 3       # W_REQUEST is payload word 3 for all three


def ring_rows(op):
    return OUT_ROWS[op] * ROWS_PER_OUT[op]


def partial_stride(dims):
    """FP32 slot of one full-attention partition: G*D accumulators then G
    (max, sum) pairs, padded to 16 B."""
    return (dims.gqa * (dims.head_dim + 2) + 3) // 4 * 4


def partition_tokens(pos, partition):
    """Actual owned tokens; arithmetic splits stay intact and ordered globally."""
    from .flash_policy import split_count, split_width
    if pos < 0 or not 0 <= partition < PARTITIONS:
        raise ValueError('invalid position/partition')
    blocks=(pos+64)//64; splits=split_count(blocks); width=split_width(blocks)
    first=splits*partition//PARTITIONS; last=splits*(partition+1)//PARTITIONS
    return range(min(pos+1,first*width*64),min(pos+1,last*width*64))


def check_geometry(dims):
    """Validate the projection, recurrent and attention tile dimensions."""
    if dims.hidden != 5120:
        raise ValueError('this implementation streams 5120-wide BF16 weight rows')
    if dims.head_dim != 256 or dims.gqa > 8:
        raise ValueError('full attention needs head_dim 256 and a GQA group that fits the warps')
    if dims.rotary_dim * 4 != dims.head_dim:
        raise ValueError('partial RoPE is expected to cover one quarter of each head')
    for op, n in OUT_ROWS.items():
        if ring_rows(op) % RING_ROWS or n > 64:
            raise ValueError('ring rows must fill whole rounds; at most 64 outputs per task')
    if dims.qkv_dim % OUT_ROWS[OP_QKV] or dims.hidden % OUT_ROWS[OP_OPROJ]:
        raise ValueError('QKV and O tiles must divide their row counts')
    if dims.inter % OUT_ROWS[OP_UPGATE] or DOWN_K % OUT_ROWS[OP_UPGATE]:
        raise ValueError('UpGate tiles must not cross Down chunks')
    if dims.hidden % OUT_ROWS[OP_DOWN] or dims.vocab % OUT_ROWS[OP_LMHEAD]:
        raise ValueError('Down and LM tiles must divide their row counts')
    if dims.q_dim % (OPROJ_CHUNKS * 8 * 4) or dims.q_dim % 16 != 0:
        raise ValueError('o_proj chunks must fit a page in whole 16 B vectors per quarter')
    if dims.linear_value_dim % (LIN_OUT_CHUNKS * 8 * 4):
        raise ValueError('out_proj chunks must fit a page in whole 16 B vectors per quarter')
    if DOWN_K % 64 or DOWN_CHUNKS != (dims.inter+DOWN_K-1)//DOWN_K:
        raise ValueError('down chunks must fit a page in whole 16 B vectors per quarter')
    if BATCH != 16 or SPARE_FIRST != 10 or SPARE_FIRST > NUM_PAGES:
        raise ValueError('B16 uses8weightpages and2activationpages')
    if STATE_FIRST != 1 or STATE_FIRST + STATE_PAGES > NUM_PAGES:
        raise ValueError('linear rawpage0 must be disjoint from statepages1..4')
    if STATE_PAGES * PAGE_BYTES < 128 * 128 * 4:
        raise ValueError('STATE_PAGES does not cover a 128 x 128 fp32 state')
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

    def __init__(self, dims, batch=BATCH):
        check_geometry(dims)
        self.dims, self.batch = dims, batch
        self.blocks_per_head = dims.head_dim // OUT_ROWS[OP_QKV]
        self.o_blocks = dims.hidden // OUT_ROWS[OP_OPROJ]
        self.upgate_blocks_per_chunk = 256 // OUT_ROWS[OP_UPGATE]
        self.down_blocks = dims.hidden // OUT_ROWS[OP_DOWN]
        self.qkv_blocks = dims.qkv_dim // OUT_ROWS[OP_QKV]
        self.lin_in_blocks = dims.conv_dim // OUT_ROWS[OP_LIN_IN]
        self.lin_z_blocks = dims.linear_value_dim // OUT_ROWS[OP_LIN_IN]
        self.conv_blocks = dims.conv_dim // CONV_ROWS
        self.out_blocks = dims.hidden // OUT_ROWS[OP_LIN_OUT]
        self.names, self._base = [], {}
        full = [
            # q_proj emits a query and a gate head-group per query head, so the
            # fused row block spans 2*heads + 2*kv_heads head-sized groups.
            ('qkv_head', 2 * dims.heads + 2 * dims.kv_heads),  # target blocks_per_head
            # One counter per request: only that request's attention output is
            # finished when its kv_heads have all merged.
            ('attn', dims.kv_heads * self.batch),                          # target kv_heads each
            ('oproj_reduce', self.o_blocks),               # arrive_last, OPROJ_CHUNKS
            ('oproj', 1),                                  # target o_blocks
            # arrive_last, PARTITIONS, indexed [request][kv_head]
            ('attn_partial', dims.kv_heads * self.batch),
        ]
        linear = [
            ('lin_ready', dims.linear_value_heads),  # ten exact projection arrivals per head
            ('lin_conv_read', self.batch * dims.linear_key_heads),                      # target conv_blocks per request
            ('lin_state', dims.linear_value_heads // STATE_HEADS_PER_BANK),  # all requests in one K bank
            ('lin_out_reduce', self.out_blocks),           # arrive_last, LIN_OUT_CHUNKS
            ('lin_out', 1),                                # target out_blocks
        ]
        shared = [('input_norm', 1), ('mlp_norm', 1),
            ('upgate_chunk', dims.inter // 256),          # target upgate_blocks_per_chunk
            ('down_reduce', self.down_blocks),             # arrive_last, n_down_chunks
            ('down', 1),                                   # target down_blocks
        ]
        for layer, kind in enumerate(dims.layer_types):
            per_layer = (full if layer in set(dims.full_layers) else linear) + shared
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f'L{layer}.{purpose}[{i}]' if n > 1 else f'L{layer}.{purpose}'
                               for i in range(n)]

        self._base[(dims.layers, 'final_norm')] = len(self.names)
        self.names.append('final_norm')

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
class SharedNorm(Matvec):
    """Normalize request `start` at the input, MLP or final boundary (`chunk` 0–2)."""
    opcode = OP_NORM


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
    """final RMSNorm -> lm_head rows -> logits (bf16-rounded, stored FP32)."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class RmsLinearIn(Matvec):
    """input RMSNorm -> in_proj_qkv / in_proj_z / in_proj_b / in_proj_a rows.

    `chunk` selects which projection this tile belongs to: 0 is the fused
    [q; k; v] conv input, 1 is the gate z, 2 is the per-head b and a scalars
    (in_proj_b and in_proj_a, one row per value head each). Chunk 2 is a single
    task per layer: 96 rows of 5120 is 1.0 MB against the layer's 231 MB.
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
    request: int = 0

    @property
    def end(self):
        return self.start + 1

    def payload(self):
        if not 0 <= self.request < BATCH:
            raise ValueError('request in [0, BATCH) required')
        return (self.layer, self.start, self.end, self.request)


@dataclass(kw_only=True)
class LinearState(MkInst):
    """Gated delta rule for one value head: a [k_dim, v_dim] state update.

    S <- S * exp(g); delta = (v - S^T k) * beta; S <- S + k (x) delta;
    out = S^T q. Independent per head, so the 48 heads of a layer are 48 tasks.
    """
    opcode = OP_LIN_STATE
    layer: int
    head: int
    conv_reduce: int
    publish: int
    request: int = 0

    @property
    def end(self):
        return self.head + 1

    def payload(self):
        if self.head < 0 or self.publish < 0:
            raise ValueError('nonnegative head and publication counter required')
        if not 0 <= self.request < BATCH:
            raise ValueError('request in [0, BATCH) required')
        return (self.layer, self.head, self.end, self.request, self.publish, self.conv_reduce)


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
    request: int = 0

    def payload(self):
        if not 0 <= self.partition < PARTITIONS or self.final_signal < 0:
            raise ValueError('partition in [0,16) and a final publication counter required')
        if not 0 <= self.request < BATCH:
            raise ValueError('request in [0, BATCH) required')
        return (self.layer, self.kv_head, self.partition, self.request, PARTITIONS,
                self.final_signal)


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

KV_BANKS = 2
