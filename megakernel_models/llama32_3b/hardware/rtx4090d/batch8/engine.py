"""llama32_3b operator bindings and launch defaults for rtx4090d batch8."""
from megakernel_models.buffers import DenseLayout
from megakernel_models.runtime import DenseEngine
from ....config import LlamaDims
from . import dag, instructions
from .ops import events
from .ops.dispatch import RoleOps
from .ops.prefetch import PrefetchVM, WeightPrefetch


class MegakernelEngine(DenseEngine):
    hardware = "rtx4090d"
    model_name = "llama32_3b"
    batch = instructions.BATCH
    dimensions = LlamaDims
    dag, instructions = dag, instructions
    counters_type = instructions.CounterLayout
    roles = RoleOps
    layout = DenseLayout(weights="addresses")
    runtime = dict(page_bytes=8192, num_pages=11, scratch_bytes=4096,
                   max_dynamic_semaphores=events.ATTENTION_SEMAPHORES, timing_words=events.TIMING_WORDS,
                   smid_word=events.PHYSICAL_SM_WORD)
    prefetch = PrefetchVM, WeightPrefetch

    @classmethod
    def from_hf(cls, model, tokenizer, *, mapped_embedding=False, **options):
        if mapped_embedding:
            raise ValueError("tied embedding must remain on device")
        return super().from_hf(model, tokenizer, **options)
