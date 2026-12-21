"""qwen3_17b operator bindings and launch defaults for rtx4090d batch8."""
from megakernel_models.buffers import DenseLayout
from megakernel_models.runtime import DenseEngine
from ....config import QwenDims
from . import dag, instructions
from .ops import events
from .ops.dispatch import RoleOps
from .ops.prefetch import PrefetchVM, WeightPrefetch


class MegakernelEngine(DenseEngine):
    hardware = "rtx4090d"
    model_name = "qwen3_17b"
    batch = instructions.BATCH
    dimensions = QwenDims
    dag, instructions = dag, instructions
    counters_type = instructions.CounterLayout
    roles = RoleOps
    layout = DenseLayout(weights="joint_norms", qk_norm=True, tail=(14, 6, 8, 16))
    runtime = dict(page_bytes=8192, num_pages=11, scratch_bytes=4096,
                   max_dynamic_semaphores=events.ATTENTION_SEMAPHORES, timing_words=events.TIMING_WORDS,
                   smid_word=events.PHYSICAL_SM_WORD)
    prefetch = PrefetchVM, WeightPrefetch
