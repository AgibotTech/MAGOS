"""Opcodes, instruction words and the counter layout of the Llama-3.1-8B batch8
decode megakernel.

Eight requests share every weight tile. One matvec instruction stages 64 weight
rows x K_TILE=512 (64 KiB, eight pages of eight rows) and the K=512 slice of all
eight requests (8 KiB, one page), and reduces it on tensor cores (mma.sync
m16n8k16): consumer warp w owns rows [16 (w // 4), +16) and the K slice
[128 (w % 4), +128); the four partials of a row group are summed in fixed warp
order. One page holds the sixteen warps' 16x8 fp32 partials; one page is spare.

Llama-3.1-8B's hidden width 4096 and intermediate width 14336 are multiples of 512;
K_TILE is 512 (the Qwen3-4B batch8 geometry) and every projection is split over
n_chunks = width / 512 chunks of the reduction axis; the last arriving chunk of
an output tile runs the epilogue (fp32 sum in fixed chunk order, then the op's
own output).
  QKV      64 rows of w_qkv                          hidden / 512 = 8 chunks
  O        64 rows of w_o                            q_dim  / 512 = 8 chunks
  UpGate   32 gate rows + the same 32 up rows        hidden / 512 = 8 chunks
  Down     64 rows of w_down                         inter  / 512 = 28 chunks
  LM head  64 vocabulary rows (untied)               hidden / 512 = 8 chunks

RMSNorm's sum of squares needs whole hidden rows: the last arriver of an O or
Down tile writes norm_stats[site, tile, request] for the 64 hidden rows it
produced, and a normalising matvec sums the 64 tile entries of its request. One
OP_NORMST task computes the layer-0 (embedding) entries. Sites: 2 l attention
norm of layer l, 2 l + 1 its MLP norm, 2 L the final norm.

Attention runs per (layer, kv_head, request, partition); Llama has no per-head
q/k norm, RoPE (llama3 scaling, host tables from Transformers) acts on raw q/k. Histories of at most FAST_HISTORY tokens run in
partition 0 alone (see ops/attention.py); otherwise partition q owns the q-th
block counted from the newest end, partition 0 also owns the current token, and
the last arriving partition merges in fixed partition order.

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
K_TILE = 512           # every matvec instruction reduces exactly this many K elements
ROWS = 64              # output rows of a QKV/O/Down/LM tile (four mma M-tiles)
UPGATE_ROWS = 32       # intermediate rows of an UpGate tile (gate + up = 64 weight rows)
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
        raise ValueError('batch8 tiles need hidden/q_dim/inter as multiples of K_TILE=512')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.hidden % ROWS:
        raise ValueError('model dimensions must cover complete 64-row output tiles')
    if dims.inter % UPGATE_ROWS or K_TILE % UPGATE_ROWS:
        raise ValueError('intermediate width must cover complete UpGate tiles')
    if dims.head_dim != 128 or dims.gqa != 4:
        raise ValueError('attention lanes assume head_dim 128 and four q heads per kv head')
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


class CounterLayout:
    """Flat int32 counter array of one decode step (VM `bar`), allocated per
    (layer, purpose). Each counter has exactly one meaning and target."""

    def __init__(self, dims: LlamaDims):
        check_dims(dims)
        self.dims = dims
        self.tiles_per_head = dims.head_dim // ROWS          # 2
        self.qkv_tiles = dims.qkv_dim // ROWS                # 96
        self.hidden_tiles = dims.hidden // ROWS              # 64
        self.o_chunks = chunks(dims, OP_OPROJ)               # 8
        self.qkv_chunks = chunks(dims, OP_QKV)               # 8
        self.upgate_chunks = chunks(dims, OP_UPGATE)         # 8
        self.down_chunks = chunks(dims, OP_DOWN)             # 28
        self.lm_chunks = chunks(dims, OP_LMHEAD)             # 8
        self.upgate_tiles = dims.inter // UPGATE_ROWS        # 448
        self.upgate_per_chunk = K_TILE // UPGATE_ROWS        # 16 UpGate tiles per Down chunk
        self.lm_tiles = dims.vocab // ROWS                   # 2004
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
    """RMSNorm(input_layernorm) slice -> 64 rows of [q; k; v] -> qkv_out (last chunk)."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class OProjPartial(SplitK):
    """attn_out -> 64 rows of o_proj; last chunk adds the residual into hidden."""
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class RmsUpGatePartial(SplitK):
    """RMSNorm(post_attention_layernorm) slice -> silu(gate) * up -> silu_out (last chunk)."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class DownProjPartial(SplitK):
    """silu_out -> 64 rows of down_proj; last chunk adds the residual into hidden."""
    opcode = OP_DOWN


@dataclass(kw_only=True)
class RmsLmHeadPartial(SplitK):
    """RMSNorm(final norm) slice -> 64 lm_head rows (untied) -> logits (last chunk)."""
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
    """RoPE of one request's current token, attention over one
    history partition; partition 0 appends the current K/V row."""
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
