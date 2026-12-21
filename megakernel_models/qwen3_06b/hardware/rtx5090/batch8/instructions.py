"""Opcodes, instruction words and the counter layout of the batch8 decode megakernel.

Eight requests share every weight tile. Each matvec instruction stages one
32 KiB weight tile (16 rows x K=1024, four pages) and the K=1024 activation
slice of all eight requests (two pages), then reduces it on tensor cores
(mma.sync m16n8k16): every consumer warp owns a 64-wide K slice of the whole
16x8 output, and partials are summed in fixed warp order. Four weight pages
leave four free pages, so the next instruction's weights stage concurrently.
  QKV      16 rows of w_qkv                          K = hidden
  O        16 rows of w_o, one of q_dim/1024 K chunks (fp32 split-K partial)
  UpGate   8 gate rows + the same 8 up rows (one m16 tile)
  Down     16 rows of w_down, one of inter/1024 K chunks (fp32 split-K partial)
  LM head  16 vocabulary rows                         K = hidden
The last of an O/Down tile's chunk partials adds the residual into hidden.

Attention runs per (layer, kv_head, request, partition): partition p owns the
contiguous history [p*pos//P, (p+1)*pos//P) of its request; the last partition
also owns the current token and writes its K/V row. The last arriving partition
merges the P partials and publishes attn_out for that request and KV head.

Word layout: [opcode, sync header (HEADER_WORDS - 1 words), payload]
  matvec:     layer, start_tile, end_tile, chunk, reduce_base, n_chunks
  attention:  layer, kv_head, request, partition, n_partitions, final_signal
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Instruction, Signal, Wait, header

from ....config import QwenDims

BATCH = 8
K_TILE = 1024          # every matvec reduces exactly this many K elements
ROWS = 16              # output rows of a QKV/O/Down/LM tile (mma M)
UPGATE_ROWS = 8        # intermediate rows of an UpGate tile (gate + up = 16 weight rows)
PARTITIONS = 2         # attention partitions per (layer, kv_head, request)

OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN = 1, 3, 4, 5, 6, 7
OP_NAMES = {
    OP_QKV: "rms_qkv", OP_OPROJ: "o_proj_partial", OP_UPGATE: "rms_upgate_silu",
    OP_DOWN: "down_proj_partial", OP_LMHEAD: "rms_lm_head", OP_ATTN: "attention_partial",
}

# Payload word indices (device side).
W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = HEADER_WORDS + 1
W_END = W_REQUEST = HEADER_WORDS + 2
W_CHUNK = W_PARTITION = HEADER_WORDS + 3
W_RED_BASE = W_N_PARTITIONS = HEADER_WORDS + 4
W_N_CHUNKS = W_FINAL_SIGNAL = HEADER_WORDS + 5


def check_dims(dims: QwenDims):
    if dims.hidden != K_TILE or dims.q_dim % K_TILE or dims.inter % K_TILE:
        raise ValueError('batch8 tiles need hidden == 1024 and q_dim/inter multiples of 1024')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.inter % UPGATE_ROWS:
        raise ValueError('model dimensions must cover complete implementation tiles')
    if dims.head_dim != 128 or dims.gqa > 2:
        raise ValueError('attention lanes assume head_dim 128 and at most two q heads per kv head')
    if dims.kv_heads % (dims.q_dim // K_TILE):
        raise ValueError('each O-projection K chunk must hold whole KV heads')


def partial_stride(dims):
    """FP32 partial: G*D accumulators, then G pairs (max, sum), padded to 16 B."""
    return (dims.gqa * (dims.head_dim + 2) + 3) // 4 * 4


def partition_range(pos, partition):
    """History tokens [lo, hi) of one partition; the last also owns token pos."""
    if pos < 0 or not 0 <= partition < PARTITIONS:
        raise ValueError('nonnegative position and partition in [0, PARTITIONS) required')
    return partition * pos // PARTITIONS, (partition + 1) * pos // PARTITIONS


class CounterLayout:
    """Flat int32 counter array of one decode step (VM `bar`), allocated per
    (layer, purpose). Each counter has exactly one meaning and target."""

    def __init__(self, dims: QwenDims):
        check_dims(dims)
        self.dims = dims
        self.tiles_per_head = dims.head_dim // ROWS
        self.hidden_tiles = dims.hidden // ROWS
        self.o_chunks = dims.q_dim // K_TILE
        self.down_chunks = dims.inter // K_TILE
        self.upgate_per_chunk = K_TILE // UPGATE_ROWS
        self.attn_publications = dims.kv_heads * BATCH
        self.names: list[str] = []
        self._base: dict[tuple[int, str], int] = {}
        per_layer = [
            ("qkv_head", dims.heads + 2 * dims.kv_heads),   # target tiles_per_head
            ("attn_arrival", dims.kv_heads * BATCH),        # target PARTITIONS (arrive_last)
            ("attn", self.o_chunks),                       # target heads per chunk * BATCH
            ("oproj_reduce", self.hidden_tiles),            # target o_chunks (arrive_last)
            ("oproj", 1),                                   # target hidden_tiles
            ("upgate_chunk", self.down_chunks),             # target upgate_per_chunk
            ("down_reduce", self.hidden_tiles),             # target down_chunks (arrive_last)
            ("down", 1),                                    # target hidden_tiles
        ]
        for layer in range(dims.layers):
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f"L{layer}.{purpose}[{i}]" if n > 1 else f"L{layer}.{purpose}"
                               for i in range(n)]

    @property
    def size(self) -> int:
        return len(self.names)

    def base(self, layer: int, purpose: str) -> int:
        return self._base[(layer, purpose)]

    def arrival(self, layer: int, kv_head: int, request: int) -> int:
        if not (0 <= kv_head < self.dims.kv_heads and 0 <= request < BATCH):
            raise ValueError('kv head/request outside model dimensions')
        return self.base(layer, 'attn_arrival') + kv_head * BATCH + request

    def name(self, idx: int) -> str:
        return self.names[idx]


@dataclass(kw_only=True)
class MkInst:
    waits: tuple[Wait, ...] = ()
    signal: Signal | None = None
    opcode = 0

    def payload(self) -> tuple[int, ...]:
        raise NotImplementedError

    def encode(self) -> Instruction:
        return Instruction(self.opcode, (*header(self.waits, self.signal), *self.payload()))


@dataclass(kw_only=True)
class TileRange(MkInst):
    """One output tile; start is the tile index in the op's own tile size."""
    layer: int
    start: int
    end: int

    def payload(self):
        if self.end != self.start + 1 or self.start < 0:
            raise ValueError('batch8 matvec instructions cover exactly one tile')
        return (self.layer, self.start, self.end)


@dataclass(kw_only=True)
class RmsQkv(TileRange):
    """hidden[8] -> RMSNorm(input_layernorm) -> 32 fused [q; k; v] rows -> qkv_out."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class RmsUpGateSilu(TileRange):
    """RMSNorm(post_attention_layernorm) -> silu(gate) * up -> silu_out, 16 rows."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class RmsLmHead(TileRange):
    """RMSNorm(final norm) -> 32 lm_head rows -> logits (fp32 of a bf16 result)."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class SplitKResidual(TileRange):
    """part[chunk][8][rows] = W[rows, chunk K] x[8, chunk K] (fp32); the last of
    n_chunks contributors (counter reduce_base + tile) sets
    hidden[8][rows] = bf16(hidden + bf16(sum_c part[c]))."""
    chunk: int
    reduce_base: int
    n_chunks: int

    def payload(self):
        if not 0 <= self.chunk < self.n_chunks:
            raise ValueError('chunk outside split-K range')
        return (*super().payload(), self.chunk, self.reduce_base, self.n_chunks)


@dataclass(kw_only=True)
class OProjPartial(SplitKResidual):
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class DownProjPartial(SplitKResidual):
    opcode = OP_DOWN


@dataclass(kw_only=True)
class AttnPartial(MkInst):
    """q/k norm + RoPE of one request's current token, attention over one
    history partition; the last partition appends the current K/V row."""
    opcode = OP_ATTN
    layer: int
    kv_head: int
    request: int
    partition: int
    final_signal: int

    def payload(self):
        if not 0 <= self.partition < PARTITIONS or not 0 <= self.request < BATCH:
            raise ValueError('attention partition/request outside the compiled geometry')
        if self.final_signal < 0:
            raise ValueError('final publication needs a nonnegative counter')
        return (self.layer, self.kv_head, self.request, self.partition, PARTITIONS, self.final_signal)
