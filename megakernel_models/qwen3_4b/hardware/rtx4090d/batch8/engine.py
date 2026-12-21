"""qwen3_4b operator bindings and launch defaults for rtx4090d batch8."""
from megakernel_models.buffers import DenseLayout
from megakernel_models.runtime import DenseEngine
from ....config import QwenDims
from . import dag, instructions
from .ops import events
from .ops.dispatch import RoleOps
from .ops.prefetch import PrefetchVM, WeightPrefetch


class MegakernelEngine(DenseEngine):
    hardware = "rtx4090d"
    model_name = "qwen3_4b"
    batch = instructions.BATCH
    dimensions = QwenDims
    dag, instructions = dag, instructions
    counters_type = instructions.CounterLayout
    roles = RoleOps
    layout = DenseLayout(weights="separate_addresses", qk_norm=True)
    runtime = dict(page_bytes=8192, num_pages=11, scratch_bytes=4096, remap_pages=False,
                   max_dynamic_semaphores=32, timing_words=events.TIMING_WORDS,
                   smid_word=events.PHYSICAL_SM_WORD)
    prefetch = PrefetchVM, WeightPrefetch
    always_prefetch_vm = True
