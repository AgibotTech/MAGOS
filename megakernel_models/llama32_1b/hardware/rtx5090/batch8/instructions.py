"""Opcodes, instruction words and the counter layout of the Llama-3.2-1B batch8
decode megakernel.

Eight requests share every weight tile. One matvec instruction stages 32 weight
rows x K_TILE=1024 (64 KiB, eight pages) and the K=1024 slice of all eight
requests (16 KiB, two pages), and reduces it on tensor cores (mma.sync m16n8k16):
consumer warp w owns rows [16 (w // 8), +16) and the K slice [128 (w % 8), +128),
and the eight partials of one row group are summed in fixed warp order.

Llama's hidden width is 2048 and its intermediate width 8192: two and eight K
tiles. Every projection is therefore split over n_chunks = width / K_TILE
chunks of the reduction axis, and the last arriving chunk of an output tile runs
the epilogue (fp32 sum in fixed chunk order, then that op's own output).
  QKV      32 rows of w_qkv                          hidden / 1024 = 2 chunks
  O        32 rows of w_o                            q_dim  / 1024 = 2 chunks
  UpGate   16 gate rows + the same 16 up rows        hidden / 1024 = 2 chunks
  Down     32 rows of w_down                         inter  / 1024 = 8 chunks
  LM head  32 vocabulary rows                        hidden / 1024 = 2 chunks

No K tile spans a whole hidden row, so RMSNorm's sum of squares cannot be
computed inside a QKV/UpGate/LM instruction. The producers of the residual
stream already own complete rows: the last arriver of an O or Down tile writes
32 new hidden rows of every request and also stores their sum of squares as
norm_stats[site, tile, request]. A normalising instruction then sums the 64
tile entries of its request in a fixed order. The layer-0 attention norm reads
the embedding, which no producer writes, so one OP_NORMST task computes those
64 x 8 entries with the same arithmetic before any QKV task. Sites: 2 l is the
attention norm of layer l, 2 l + 1 its MLP norm, 2 L the final norm.

Attention runs per (layer, kv_head, request, partition): partition p owns the
contiguous history [p*pos//P, (p+1)*pos//P) of its request; the last partition
also owns the current token and writes its K/V row. The last arriving partition
merges the P partials and publishes attn_out for that request and KV head.

Word layout: [opcode, sync header (HEADER_WORDS - 1 words), payload]
  matvec:     layer, start_tile, end_tile, chunk, reduce_base, n_chunks
  attention:  layer, kv_head, request, partition, n_partitions, final_signal
  normst:     layer (always 0: site 0)
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header
from Megatemplate.instruction import Instruction

from ....config import LlamaDims

BATCH = 8
K_TILE = 1024          # every matvec instruction reduces exactly this many K elements
ROWS = 32              # output rows of a QKV/O/Down/LM tile (two mma M-tiles)
UPGATE_ROWS = 16       # intermediate rows of an UpGate tile (gate + up = 32 weight rows)
PARTITIONS = 2         # attention partitions per (layer, kv_head, request)

OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN, OP_NORMST = 1, 3, 4, 5, 6, 7, 8
MATVEC_OPS = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD)
OP_NAMES = {
    OP_QKV: "rms_qkv_partial", OP_OPROJ: "o_proj_partial", OP_UPGATE: "rms_upgate_partial",
    OP_DOWN: "down_proj_partial", OP_LMHEAD: "rms_lm_head_partial", OP_ATTN: "attention_partial",
    OP_NORMST: "embedding_norm_stats",
}

# Payload word indices (device side).
W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = HEADER_WORDS + 1
W_END = W_REQUEST = HEADER_WORDS + 2
W_CHUNK = W_PARTITION = HEADER_WORDS + 3
W_RED_BASE = W_N_PARTITIONS = HEADER_WORDS + 4
W_N_CHUNKS = W_FINAL_SIGNAL = HEADER_WORDS + 5


def check_dims(dims: LlamaDims):
    if dims.hidden % K_TILE or dims.q_dim % K_TILE or dims.inter % K_TILE:
        raise ValueError('batch8 tiles need hidden/q_dim/inter as multiples of K_TILE=1024')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.hidden % ROWS:
        raise ValueError('model dimensions must cover complete 32-row output tiles')
    if dims.inter % UPGATE_ROWS:
        raise ValueError('intermediate width must cover complete UpGate tiles')
    if dims.head_dim != 64 or dims.gqa != 4:
        raise ValueError('attention lanes assume head_dim 64 and four q heads per kv head')
    if dims.kv_heads % (dims.q_dim // K_TILE):
        raise ValueError('each O-projection K chunk must hold whole KV heads')
    if dims.hidden // ROWS > 64:
        raise ValueError('a norm site sums at most two tile entries per lane')


def chunks(dims, opcode):
    """K chunks of one output tile of `opcode`."""
    width = {OP_QKV: dims.hidden, OP_OPROJ: dims.q_dim, OP_UPGATE: dims.hidden,
             OP_DOWN: dims.inter, OP_LMHEAD: dims.hidden}[opcode]
    return width // K_TILE


def norm_sites(dims):
    return 2 * dims.layers + 1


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

    def __init__(self, dims: LlamaDims):
        check_dims(dims)
        self.dims = dims
        self.tiles_per_head = dims.head_dim // ROWS          # 2
        self.qkv_tiles = dims.qkv_dim // ROWS                # 96
        self.hidden_tiles = dims.hidden // ROWS              # 64
        self.o_chunks = chunks(dims, OP_OPROJ)               # 2
        self.qkv_chunks = chunks(dims, OP_QKV)               # 2
        self.upgate_chunks = chunks(dims, OP_UPGATE)         # 2
        self.down_chunks = chunks(dims, OP_DOWN)             # 8
        self.lm_chunks = chunks(dims, OP_LMHEAD)             # 2
        self.upgate_tiles = dims.inter // UPGATE_ROWS        # 512
        self.upgate_per_chunk = K_TILE // UPGATE_ROWS        # 64 UpGate tiles per Down chunk
        self.lm_tiles = dims.vocab // ROWS                   # 4008
        self.heads_per_chunk = dims.kv_heads // self.o_chunks
        self.names: list[str] = []
        self._base: dict[tuple[int, str], int] = {}
        per_layer = [
            ("qkv_reduce", self.qkv_tiles),                 # target qkv_chunks (arrive_last)
            ("qkv_head", dims.heads + 2 * dims.kv_heads),   # target tiles_per_head
            ("attn_arrival", dims.kv_heads * BATCH),        # target PARTITIONS (arrive_last)
            ("attn", self.o_chunks),                        # target heads_per_chunk * BATCH
            ("oproj_reduce", self.hidden_tiles),            # target o_chunks (arrive_last)
            ("oproj", 1),                                   # target hidden_tiles
            ("upgate_reduce", self.upgate_tiles),           # target upgate_chunks (arrive_last)
            ("upgate_chunk", self.down_chunks),             # target upgate_per_chunk
            ("down_reduce", self.hidden_tiles),             # target down_chunks (arrive_last)
            ("down", 1),                                    # target hidden_tiles
        ]
        self._base[(0, "normst")] = len(self.names)
        self.names.append("embedding.normst")
        for layer in range(dims.layers):
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f"L{layer}.{purpose}[{i}]" if n > 1 else f"L{layer}.{purpose}"
                               for i in range(n)]
        self._base[(dims.layers, "lm_reduce")] = len(self.names)
        self.names += [f"lm_reduce[{i}]" for i in range(self.lm_tiles)]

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
class SplitK(MkInst):
    """part[chunk][8][tile rows] = W[tile rows, chunk K] x[8, chunk K] (fp32); the
    last of n_chunks contributors (counter reduce_base + tile) writes the output."""
    layer: int
    start: int
    end: int
    chunk: int
    reduce_base: int
    n_chunks: int

    def payload(self):
        if self.end != self.start + 1 or self.start < 0:
            raise ValueError('batch8 matvec instructions cover exactly one tile')
        if not 0 <= self.chunk < self.n_chunks:
            raise ValueError('chunk outside split-K range')
        return (self.layer, self.start, self.end, self.chunk, self.reduce_base, self.n_chunks)


@dataclass(kw_only=True)
class RmsQkvPartial(SplitK):
    """RMSNorm(input_layernorm) slice -> 32 rows of [q; k; v] -> qkv_out (last chunk)."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class OProjPartial(SplitK):
    """attn_out -> 32 rows of o_proj; last chunk adds the residual into hidden."""
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class RmsUpGatePartial(SplitK):
    """RMSNorm(post_attention_layernorm) slice -> silu(gate) * up -> silu_out (last chunk)."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class DownProjPartial(SplitK):
    """silu_out -> 32 rows of down_proj; last chunk adds the residual into hidden."""
    opcode = OP_DOWN


@dataclass(kw_only=True)
class RmsLmHeadPartial(SplitK):
    """RMSNorm(final norm) slice -> 32 lm_head rows -> logits (last chunk)."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class EmbeddingNormStats(MkInst):
    """norm_stats[0, tile, request] for the layer-0 input (the embedding)."""
    opcode = OP_NORMST
    layer: int = 0

    def payload(self):
        return (self.layer,)


@dataclass(kw_only=True)
class AttnPartial(MkInst):
    """RoPE of one request's current token, attention over one history
    partition; the last partition appends the current K/V row."""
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
