"""Batch 1 launch and instruction layout for Qwen3.8-27B on H100."""
import torch

from Megatemplate.instruction import tensorize

from ..engine import H100Engine
from . import buffers, dag
from .instructions import BATCH, NUM_PAGES, CounterLayout
from .page_layout import PAGE_BYTES
from .ops.dispatch import RoleOps
from .ops.events import TIMING_WORDS, PHYSICAL_SM_WORD, SCRATCH_BYTES


class MegakernelEngine(H100Engine):
    batch = BATCH
    buffers, dag = buffers, dag
    counters_type = CounterLayout
    roles = RoleOps
    tiled_state = False
    runtime = dict(max_dynamic_semaphores=32, page_bytes=PAGE_BYTES, num_pages=NUM_PAGES, timing_words=TIMING_WORDS,
                   scratch_bytes=SCRATCH_BYTES, smid_word=PHYSICAL_SM_WORD)

    def encode_queues(self, queues):
        from .instructions import NORM_PROJECTIONS, W_LAYER, W_REUSE_NORM

        # Each launch starts with a miss. Only norm projections update the cached row.
        words = tensorize(self._graph, queues, instruction_words=self.cfg.instruction_words)
        for worker in words:
            opcode = worker[:, 0]
            uses_norm = torch.zeros_like(opcode, dtype=torch.bool)
            for projection in NORM_PROJECTIONS:
                uses_norm |= opcode == projection
            indices = uses_norm.nonzero().flatten()
            previous, current = indices[:-1], indices[1:]
            same_layer = worker[previous, W_LAYER] == worker[current, W_LAYER]
            worker[current, W_REUSE_NORM] = (same_layer & (opcode[previous] == opcode[current])).int()
        return words.to(self.bufs.bar.device)
