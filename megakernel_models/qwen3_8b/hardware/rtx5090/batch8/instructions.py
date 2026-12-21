"""Instruction and counter ABI for Qwen3-8B batch-eight decode.

Attention tasks cover all four query heads of one request and KV head.
Each partition contributes its local softmax state to a last-arriver merge.
All contexts share the same projection tiles, counter layout and queues.
"""
from dataclasses import dataclass

from Megatemplate.instruction import HEADER_WORDS, Signal, Wait, header
from Megatemplate.instruction import Instruction

from ....config import QwenDims

BATCH = 8
K_TILE = 1024          # allocation alignment in columns
QKV_ROWS = 16         # full-K QKV output tile; every request remains present
ROWS = 32              # output rows of an O/Down/LM task
UPGATE_ROWS = 16       # intermediate rows of an UpGate tile (gate + up = 32 weight rows)
PARTITIONS = 2         # independent key-axis partitions per request and KV head
ATTN_QUERY_GROUPS = 1  # all four query heads share the same KV work

OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD, OP_ATTN, OP_NORMST = 1, 3, 4, 5, 6, 7, 8
MATVEC_OPS = (OP_QKV, OP_OPROJ, OP_UPGATE, OP_DOWN, OP_LMHEAD)
OP_NAMES = {
    OP_QKV: "rms_qkv_partial", OP_OPROJ: "o_proj_partial", OP_UPGATE: "rms_upgate_partial",
    OP_DOWN: "down_proj_partial", OP_LMHEAD: "rms_lm_head_partial", OP_ATTN: "attention_partial",
    OP_NORMST: "exact_rstd",
}

# Payload word indices (device side).
W_LAYER = HEADER_WORDS
W_START = W_KV_HEAD = HEADER_WORDS + 1
W_END = W_REQUEST = HEADER_WORDS + 2
W_CHUNK = W_PARTITION = HEADER_WORDS + 3
W_RED_BASE = W_N_PARTITIONS = HEADER_WORDS + 4
W_N_CHUNKS = W_FINAL_SIGNAL = HEADER_WORDS + 5
W_QUERY_GROUP = HEADER_WORDS + 6


def check_dims(dims: QwenDims):
    if dims.hidden % K_TILE or dims.q_dim % K_TILE or dims.inter % K_TILE:
        raise ValueError('batch8 tiles need hidden/q_dim/inter as multiples of K_TILE=1024')
    if dims.head_dim % ROWS or dims.qkv_dim % ROWS or dims.vocab % ROWS or dims.hidden % ROWS:
        raise ValueError('model dimensions must cover complete 32-row output tiles')
    if dims.inter % UPGATE_ROWS or K_TILE % UPGATE_ROWS:
        raise ValueError('intermediate width must cover complete UpGate tiles')
    if dims.head_dim != 128 or dims.gqa != 4:
        raise ValueError('attention lanes assume head_dim 128 and four q heads per kv head')
    if dims.kv_heads % (dims.q_dim // K_TILE):
        raise ValueError('each O-projection K chunk must hold whole KV heads')
    if dims.hidden // ROWS > 128:
        raise ValueError('a norm site sums at most four tile entries per lane')


def chunks(dims, opcode):
    """K chunks of one output tile of `opcode`."""
    width = {OP_QKV: dims.hidden, OP_OPROJ: dims.q_dim, OP_UPGATE: dims.hidden,
             OP_DOWN: dims.inter, OP_LMHEAD: dims.hidden}[opcode]
    return 1


def norm_sites(dims):
    return 2 * dims.layers + 1


def partial_stride(dims):
    """FP32 partial: G*D accumulators, then G pairs (max, sum), padded to 16 B."""
    return (dims.gqa * (dims.head_dim + 2) + 3) // 4 * 4


class CounterLayout:
    """Flat int32 counter array of one decode step (VM `bar`), allocated per
    (layer, purpose). Each counter has exactly one meaning and target."""

    def __init__(self, dims: QwenDims):
        check_dims(dims)
        self.dims = dims
        self.tiles_per_head = dims.head_dim // QKV_ROWS
        self.qkv_tiles = dims.qkv_dim // QKV_ROWS
        self.hidden_tiles = dims.hidden // ROWS              # 128
        self.o_chunks = chunks(dims, OP_OPROJ)               # 1
        self.qkv_chunks = chunks(dims, OP_QKV)               # 1
        self.upgate_chunks = chunks(dims, OP_UPGATE)         # 1
        self.down_chunks = chunks(dims, OP_DOWN)             # 1
        self.lm_chunks = chunks(dims, OP_LMHEAD)             # 1
        self.upgate_tiles = dims.inter // UPGATE_ROWS        # 768
        self.upgate_per_chunk = dims.inter // UPGATE_ROWS    # 768 producers of full-K Down
        self.lm_tiles = dims.vocab // ROWS                   # 4748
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
        self.names.append("rstd[0]")
        for layer in range(dims.layers):
            for purpose, n in per_layer:
                self._base[(layer, purpose)] = len(self.names)
                self.names += [f"L{layer}.{purpose}[{i}]" if n > 1 else f"L{layer}.{purpose}"
                               for i in range(n)]
        self._base[(dims.layers, "lm_reduce")] = len(self.names)
        self.names += [f"lm_reduce[{i}]" for i in range(self.lm_tiles)]
        self._rstd_base = len(self.names)
        self.names += [f"rstd[{site}]" for site in range(1, norm_sites(dims))]

    def norm_counter(self, site: int) -> int:
        if not 0 <= site < norm_sites(self.dims):
            raise ValueError('norm site outside model')
        return self.base(0, 'normst') if site == 0 else self._rstd_base + site - 1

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
    """Projection tile payload. Each task in this backend covers the full K dimension."""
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
    """Project normalized inputs onto 16 dense Q, K, or V rows."""
    opcode = OP_QKV


@dataclass(kw_only=True)
class OProjPartial(SplitK):
    """Project attention outputs onto 32 rows and add the input residual."""
    opcode = OP_OPROJ


@dataclass(kw_only=True)
class RmsUpGatePartial(SplitK):
    """Apply 16 gate and 16 up rows to the normalized residual and write SiLU(gate) * up."""
    opcode = OP_UPGATE


@dataclass(kw_only=True)
class DownProjPartial(SplitK):
    """Project the intermediate activation onto 32 rows and add the residual."""
    opcode = OP_DOWN


@dataclass(kw_only=True)
class RmsLmHeadPartial(SplitK):
    """Project the final normalized state onto 32 vocabulary rows for all requests."""
    opcode = OP_LMHEAD


@dataclass(kw_only=True)
class EmbeddingNormStats(MkInst):
    """Normalize each request at a residual site. Site zero reads the staged embeddings."""
    opcode = OP_NORMST
    layer: int = 0
    site: int = 0

    def payload(self):
        return (self.layer, self.site)


@dataclass(kw_only=True)
class AttnPartial(MkInst):
    """Attention over a KV interval. Partition zero also writes the current KV row."""
    opcode = OP_ATTN
    layer: int
    kv_head: int
    request: int
    partition: int
    query_group: int
    final_signal: int

    def payload(self):
        if not 0 <= self.partition < PARTITIONS or not 0 <= self.request < BATCH:
            raise ValueError('attention partition/request outside the compiled geometry')
        if not 0 <= self.query_group < ATTN_QUERY_GROUPS:
            raise ValueError("query group outside compiled output geometry")
        if self.final_signal < 0:
            raise ValueError('final publication needs a nonnegative counter')
        return (self.layer, self.kv_head, self.request, self.partition, PARTITIONS, self.final_signal, self.query_group)
