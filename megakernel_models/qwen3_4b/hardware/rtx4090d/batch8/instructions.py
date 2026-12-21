"""Opcodes, instruction words and the counter layout of the Qwen3-4B batch8 decode.

Eight requests share every weight tile. The tile geometry is NOT the 0.6B
backend's: there, `hidden == K_TILE == 1024`, so one instruction reduced a
complete K and the five matvecs differed only in where their rows came from.
Qwen3-4B has hidden 2560, q_dim 4096 and inter 9728, whose greatest common
divisor is 512, so no single K fits a tile and every matvec needs several K
chunks. Two ways to spend that:

  * one task per (output tile, K chunk), fp32 partials in GMEM -- the 0.6B
    split-K, extended from O/Down to all five opcodes. 36 layers x (5 + 8 + 5 +
    19) chunk factors puts the DAG past 440k tasks.
  * one task per output tile, looping K inside the instruction over
    double-buffered pages, accumulating in registers.

This backend takes the second. A 16-row chunk is 16 KiB (two pages), so two
weight buffers and two activation buffers leave four free pages, and the
instruction count stays comparable to the 0.6B asset (81,504 against 41,752).
It also deletes split-K entirely: O and Down add their residual directly, with
no fp32 partial buffers, no reduce counters and no last-arriver protocol.

  QKV      16 rows of w_qkv      K = hidden  (5 chunks)
  O        16 rows of w_o        K = q_dim   (8 chunks)
  UpGate   8 gate + the same 8 up rows (one m16 tile), K = hidden (5 chunks)
  Down     16 rows of w_down     K = inter   (19 chunks)
  LM head  16 vocabulary rows    K = hidden  (5 chunks)

RMSNorm is its own opcode here, one task per (layer, norm, request). The 0.6B
backend normalized inside every matvec because the staged activation already
WAS the whole hidden row; with K chunked, a tile holds 512 of 2560 elements and
cannot form the row's sum of squares. Recomputing it per tile would cost an
extra full-row read in each of the 1600 normed tiles of a layer, so instead
`normed` is produced once and the matvecs read it as a plain activation.

Attention has one task per (layer, kv_head, request), P=1. Tensor-core QK
and 128-key online softmax preserve the reference's block boundaries; four
consumer warps accumulate BF16 probability/value products. A 520-word FP32
partial still passes through the explicit loader/consumer/storer merge path.

Word layout: [opcode, sync header (HEADER_WORDS - 1 words), payload]
  matvec:     layer, tile,  n_chunks
  rmsnorm:    layer, 0,     request, norm_row
  attention:  layer, kv_head, request, partition, n_partitions, final_signal

The second payload word is `W_START` for every opcode: the matvec tile index,
and a literal 0 for RMSNorm, whose one publication is tile 0 of its counter.
`signal_tile` therefore needs no opcode test.
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header as encode_header
from Megatemplate.instruction import Instruction

from ....config import QwenDims

BATCH = 8
K_TILE = 512           # K elements reduced by one chunk of a matvec instruction
WARP_K = K_TILE // 16  # K elements per consumer warp: 32, two mma.sync steps
ROWS = 16              # output rows of a QKV/O/Down/LM tile (mma M)
UPGATE_ROWS = 8        # intermediate rows of an UpGate tile (gate + up = 16 weight rows)
ROWS_PER_PAGE = 8      # 8192 B page / (K_TILE * 2 B) weight or activation rows
PARTITIONS = 1         # attention partitions per (layer, kv_head, request)
# P=1 is part of the numerical implementation. Changing P requires new
# attention arithmetic, a regenerated DAG/plan and full HF validation.

OP_QKV, OP_RMS, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN = 1, 2, 3, 4, 5, 6, 7
OP_NAMES = {
    OP_QKV: "qkv", OP_RMS: "rmsnorm_row", OP_OPROJ: "o_proj", OP_UPGATE: "upgate_silu",
    OP_DOWN: "down_proj", OP_LMHEAD: "lm_head", OP_ATTN: "attention_partial",
}
MATVEC_OPCODES = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD)

# Payload word indices (device side).
W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = HEADER_WORDS + 1          # matvec tile / rms 0 / attention kv head
W_N_CHUNKS = W_REQUEST = HEADER_WORDS + 2       # matvec K chunks / rms+attention request
W_NORM_ROW = W_PARTITION = HEADER_WORDS + 3     # rms norm row / attention partition
W_N_PARTITIONS = HEADER_WORDS + 4
W_FINAL_SIGNAL = HEADER_WORDS + 5

KV_TOKENS = 32         # legacy symbol; current attention.py uses complete128-key blocks


def check_dims(dims: QwenDims):
    if dims.hidden % K_TILE or dims.q_dim % K_TILE or dims.inter % K_TILE:
        raise ValueError(f'hidden/q_dim/inter must be multiples of K_TILE={K_TILE}')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.inter % UPGATE_ROWS:
        raise ValueError('model dimensions must cover complete implementation tiles')
    if dims.head_dim != 128:
        raise ValueError('attention lanes assume head_dim 128')
    if WARP_K % 16 or K_TILE != WARP_K * 16:
        raise ValueError('K_TILE must be 16 consumer warps of a whole number of mma steps')
    if K_TILE * 2 * ROWS_PER_PAGE != 8192:
        raise ValueError('a page must hold exactly ROWS_PER_PAGE rows of K_TILE bf16')
    if PARTITIONS != 1 or dims.gqa != 4 or dims.head_dim != 128:
        raise ValueError('128-key attention requires P=1, GQA=4 and head_dim=128')
    # Q and128 scores fill the slot; winner_flag aliases its last word only
    # after SEM_PARTIAL, when no consumer reads scores anymore.
    if dims.gqa * (dims.head_dim + 128) * 4 > 4096:
        raise ValueError('attention Q and128-key scores exceed slot scratch')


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
    (layer, purpose). Each counter has exactly one meaning and target.

    Against the 0.6B batch8 layout: `oproj_reduce`/`down_reduce` are gone (the
    in-instruction K loop has no cross-instruction partials to finalize), the
    two per-layer `rms` counters are new, and `attn` is a single counter because
    an O tile now reduces the whole q_dim and so needs every head published.
    """

    def __init__(self, dims: QwenDims):
        check_dims(dims)
        self.dims = dims
        self.tiles_per_head = dims.head_dim // ROWS
        self.hidden_tiles = dims.hidden // ROWS
        self.qkv_tiles = dims.qkv_dim // ROWS
        self.upgate_tiles = dims.inter // UPGATE_ROWS
        self.lm_tiles = dims.vocab // ROWS
        self.hidden_chunks = dims.hidden // K_TILE
        self.o_chunks = dims.q_dim // K_TILE
        self.down_chunks = dims.inter // K_TILE
        self.attn_publications = dims.kv_heads * BATCH
        self.names: list[str] = []
        self._base: dict[tuple[int, str], int] = {}
        per_layer = [
            ("rms_attn", 1),                                # target BATCH
            ("qkv_head", dims.heads + 2 * dims.kv_heads),   # target tiles_per_head
            ("attn_arrival", dims.kv_heads * BATCH),        # target PARTITIONS (arrive_last)
            ("attn", dims.kv_heads),                                    # target kv_heads * BATCH
            ("oproj", 1),                                   # target hidden_tiles
            ("rms_mlp", 1),                                 # target BATCH
            ("upgate", self.down_chunks),                                  # target upgate_tiles
            ("down", 1),                                    # target hidden_tiles
        ]
        for layer in range(dims.layers):
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f"L{layer}.{purpose}[{i}]" if n > 1 else f"L{layer}.{purpose}"
                               for i in range(n)]
        # The final norm belongs to no decoder layer; index it under `layers`.
        self._base[(dims.layers, 'rms_final')] = len(self.names)
        self.names.append('rms_final')

    @property
    def size(self) -> int:
        return len(self.names)

    def norm_rows(self) -> int:
        """Rows of the stacked norm-weight tensor: two per layer, then ln_final."""
        return 2 * self.dims.layers + 1

    def norm_row(self, layer: int, kind: str) -> int:
        """Row of `norms` holding one RMSNorm weight vector."""
        if kind == 'final':
            return 2 * self.dims.layers
        if not 0 <= layer < self.dims.layers:
            raise ValueError('layer outside the model')
        return 2 * layer + {'attn': 0, 'mlp': 1}[kind]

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
class MatvecTile(MkInst):
    """One output tile reduced over `n_chunks` K chunks of K_TILE elements.

    `start`/`end` are the half-open tile range `build_collective_graph` reads to
    attribute publications; this backend always emits exactly one tile per task.
    """
    layer: int
    start: int
    end: int
    n_chunks: int

    def payload(self):
        if self.start < 0 or self.end != self.start + 1:
            raise ValueError('a matvec task publishes exactly one nonnegative tile')
        if self.n_chunks < 1:
            raise ValueError('at least one K chunk')
        return (self.layer, self.start, self.n_chunks)


@dataclass(kw_only=True)
class Qkv(MatvecTile):
    """normed[8] -> 16 fused [q; k; v] rows -> qkv_out."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class OProj(MatvecTile):
    """attn_out[8] -> 16 rows + residual -> hidden."""
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class UpGateSilu(MatvecTile):
    """normed[8] -> silu(gate) * up -> silu_out, UPGATE_ROWS rows."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class DownProj(MatvecTile):
    """silu_out[8] -> 16 rows + residual -> hidden."""
    opcode = OP_DOWN
    row_start: int
    row_count: int

    def payload(self):
        return (*super().payload(), self.row_start, self.row_count)


@dataclass(kw_only=True)
class LmHead(MatvecTile):
    """normed[8] -> 16 vocabulary rows -> logits (fp32 of a bf16 result)."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class RmsNormRow(MkInst):
    """normed[request] = HF RMSNorm(hidden[request]) * norms[norm_row], bf16.

    One task per (layer, norm, request): the row's sum of squares spans the
    whole hidden dimension, so a request's row is the smallest unit that can be
    computed independently, and the eight of them run on eight SMs at once.
    Making it one task per (layer, norm) instead would push all eight rows
    (46 KiB) through a single SM on a serial dependency barrier.

    All eight publish tile 0 of the same counter, so `start`/`end` are fixed.
    """
    opcode = OP_RMS
    start = 0
    end = 1
    layer: int
    request: int
    norm_row: int

    def payload(self):
        if not 0 <= self.request < BATCH or self.norm_row < 0:
            raise ValueError('request within the batch and a nonnegative norm row')
        return (self.layer, 0, self.request, self.norm_row)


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


def header(waits=(), signal=None):
    waits = tuple(waits)
    if any(wait.count > 32 for wait in waits):
        raise ValueError("Ada dependency waits cover at most 32 counters")
    return encode_header(waits, signal)
