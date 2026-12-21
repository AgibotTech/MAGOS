"""Batch 2 launch and instruction layout for Qwen3.8-27B on H100."""
from ..engine import H100Engine
from ..buffers import BatchedBuffers
from . import dag, instructions
from .instructions import BATCH, NUM_PAGES, CounterLayout
from .ops.dispatch import RoleOps
from .ops.events import TIMING_WORDS, PHYSICAL_SM_WORD, SCRATCH_BYTES

PAGE_BYTES = 10240

buffers = BatchedBuffers(instructions, tiled=False)


class MegakernelEngine(H100Engine):
    batch = BATCH
    buffers, dag = buffers, dag
    counters_type = CounterLayout
    roles = RoleOps
    tiled_state = buffers.tiled
    runtime = dict(max_dynamic_semaphores=32, page_bytes=PAGE_BYTES, num_pages=NUM_PAGES, timing_words=TIMING_WORDS,
                   scratch_bytes=SCRATCH_BYTES, smid_word=PHYSICAL_SM_WORD)
