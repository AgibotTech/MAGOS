"""llama32_1b operator bindings and launch defaults for rtx5090 batch8."""
import torch
from megakernel_models.buffers import DenseLayout
from megakernel_models.runtime import DenseEngine
from ....config import LlamaDims
from . import dag, instructions
from .ops import events
from .ops.dispatch import RoleOps


class MegakernelEngine(DenseEngine):
    hardware = "rtx5090"
    model_name = "llama32_1b"
    batch = instructions.BATCH
    dimensions = LlamaDims
    dag, instructions = dag, instructions
    counters_type = instructions.CounterLayout
    roles = RoleOps
    layout = DenseLayout(partial_dtype=torch.float32)
    runtime = dict(page_bytes=8192, num_pages=11, scratch_bytes=4096,
                   max_dynamic_semaphores=32, timing_words=events.TIMING_WORDS,
                   smid_word=events.PHYSICAL_SM_WORD)
