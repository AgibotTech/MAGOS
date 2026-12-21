"""Batch 16 launch and instruction layout for Qwen3.8-27B on H100."""
from ..engine import H100Engine
from ..buffers import BatchedBuffers
from . import dag, instructions
from .instructions import BATCH, NUM_PAGES, PAGE_BYTES, CounterLayout, W_QUEUE_LENGTH
from .ops.dispatch import RoleOps
from .ops.events import TIMING_WORDS, PHYSICAL_SM_WORD, SCRATCH_BYTES

buffers = BatchedBuffers(instructions, tiled=True)


class MegakernelEngine(H100Engine):
    batch = BATCH
    buffers, dag = buffers, dag
    counters_type = CounterLayout
    roles = RoleOps
    tiled_state = buffers.tiled
    runtime = dict(max_dynamic_semaphores=32, page_bytes=PAGE_BYTES, num_pages=NUM_PAGES, timing_words=TIMING_WORDS,
                   scratch_bytes=SCRATCH_BYTES, smid_word=PHYSICAL_SM_WORD)

    def encode_queues(self, queues):
        encoded = super().encode_queues(queues)
        if encoded.size(1):
            lengths = [-1 - len(queue) for queue in queues]
            encoded[:, 0, W_QUEUE_LENGTH] = encoded.new_tensor(lengths)
        return encoded
