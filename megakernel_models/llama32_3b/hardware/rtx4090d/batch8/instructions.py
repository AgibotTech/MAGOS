"""Llama-3.2-3B / RTX4090 / batch8 instruction and counter geometry.

A matvec task owns16 output rows (UpGate:8 gate+8 up), shares each weight tile
across8 requests, and streams K_TILE512 chunks through two weight/activation
page banks. QKV/O/LM use16-lane SIMT dot products; UpGate/Down use32 lanes,
matching the observed HF GEMV reduction for these actual model dimensions.
All arithmetic is CuTe device code. The compact bank-pair loop preserves FMA
order; it does not choose a different schedule by runtime context.

RMSNorm is a separate row task. Attention uses P=1/128-key blocks with
BF16 tensor-core QK and retained V pages. The graph has96600 tasks and uses
one114-queue rank/unit plan across contexts16/128/1024/8192 at capacity8208.
The five roles and dual instruction slots belong to the shared VM protocol.

Words: opcode and sync header, then layer/tile/chunk_count for matvec;
layer/0/request/norm_row for RMS; layer/KV_head/request/partition/P/final_signal
for attention. Changing task geometry invalidates old task IDs and plans.
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header
from Megatemplate.instruction import Instruction

from ....config import LlamaDims

BATCH = 8
K_TILE = 512           # K elements reduced by one chunk of a matvec instruction
WARP_K = K_TILE // 16  # K elements per consumer warp: 32, two mma.sync steps
ROWS = 16              # output rows of a QKV/O/Down/LM tile (mma M)
UPGATE_ROWS = 8        # intermediate rows of an UpGate tile (gate + up = 16 weight rows)
ROWS_PER_PAGE = 8      # 8192 B page / (K_TILE * 2 B) weight or activation rows
PARTITIONS = 1         # attention partitions per (layer, kv_head, request)
# P=1 is part of the128-key arithmetic; changing it requires a new
# implementation, regenerated DAG/cost/plan and full original-HF validation.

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

KV_TOKENS = 32         # attention history tokens per K/V bank (mirrors ops/attention.py)


def check_dims(dims: LlamaDims):
    if dims.hidden % K_TILE or dims.q_dim % K_TILE or dims.inter % K_TILE:
        raise ValueError(f'hidden/q_dim/inter must be multiples of K_TILE={K_TILE}')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.inter % UPGATE_ROWS:
        raise ValueError('model dimensions must cover complete implementation tiles')
    # `ops/attention.py` gives each lane DL = head_dim // 32 elements and finds
    # the rotate-half partner DL // 2 lane-strides away, so DL must be even:
    # head_dim a multiple of 64. The upper bound is the autovectorized fragment
    # load, which wants DL bf16 (<= 16 B) in one copy.
    if dims.head_dim % 64 or dims.head_dim > 256:
        raise ValueError('attention lanes need head_dim a multiple of 64, at most 256')
    if WARP_K % 16 or K_TILE != WARP_K * 16:
        raise ValueError('K_TILE must be 16 consumer warps of a whole number of mma steps')
    if K_TILE * 2 * ROWS_PER_PAGE != 8192:
        raise ValueError('a page must hold exactly ROWS_PER_PAGE rows of K_TILE bf16')
    # OP_RMS stages a whole hidden row and the whole norm row, one page each.
    # At hidden 4096 that is 8192 B, exactly one page with zero spare -- so
    # here the assert is reporting a tight fit, not protecting slack, and a
    # wider hidden would need the row split across pages before anything else.
    if dims.hidden * 2 > 8192:
        raise ValueError('an RMSNorm page must hold one complete hidden row')
    if PARTITIONS != 1 or dims.gqa != 3 or dims.head_dim != 128:
        raise ValueError('128-key attention requires P=1, GQA=3 and head_dim=128')
    if dims.hidden != dims.q_dim or (dims.hidden // K_TILE) % 2 or (dims.inter // K_TILE) % 2:
        raise ValueError('SIMT bank-pair loop needs equal hidden/q_dim and even K chunk counts')
    # Winner flag aliases the final score only after SEM_PARTIAL.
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

    def __init__(self, dims: LlamaDims):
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
        """Number of norm parameter addresses: two per layer, then ln_final."""
        return 2 * self.dims.layers + 1

    def norm_row(self, layer: int, kind: str) -> int:
        """Index of the original RMSNorm parameter in the address table."""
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
    """RoPE of one request's current token, attention over one history
    partition; the last partition appends the current K/V row.

    Llama has no q_norm/k_norm, so unlike the Qwen3 backends there is no
    per-head RMSNorm in front of the rotation."""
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
