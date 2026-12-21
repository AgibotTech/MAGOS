"""llama32_1b operator bindings and launch defaults for rtx4090d batch8."""
from cuda.bindings import driver as cuda
from megakernel_models.buffers import DenseLayout
from megakernel_models.runtime import DenseEngine
from ....config import LlamaDims
from . import dag, instructions
from .ops import events
from .ops.dispatch import RoleOps
from .ops.prefetch import PrefetchVM, WeightPrefetch


class MegakernelEngine(DenseEngine):
    hardware = "rtx4090d"
    model_name = "llama32_1b"
    batch = instructions.BATCH
    dimensions = LlamaDims
    dag, instructions = dag, instructions
    counters_type = instructions.CounterLayout
    roles = RoleOps
    layout = DenseLayout(weights="addresses", tail=(14, 8, 8, 16))
    runtime = dict(page_bytes=8192, num_pages=11, scratch_bytes=4096, instruction_words=19,
                   max_dynamic_semaphores=events.ATTENTION_SEMAPHORES, timing_words=events.TIMING_WORDS,
                   smid_word=events.PHYSICAL_SM_WORD)
    prefetch = PrefetchVM, WeightPrefetch

    def __init__(self, bufs, dims, embed, hw=None, **options):
        limit = cuda.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE
        status, maximum = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
            bufs.bar.device.index)
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"querying the L2 reservation failed: {status}")
        if maximum:
            status, = cuda.cuCtxSetLimit(limit, min(maximum, 48 * 1024**2))
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"setting the L2 reservation failed: {status}")
        super().__init__(bufs, dims, embed, hw, **options)
        if any(any(t.words[self.cfg.instruction_words:]) for t in self._graph.tasks):
            raise ValueError("instruction slot is smaller than the DAG record")

    def encode_queues(self, queues):
        from Megatemplate.instruction import tensorize
        return tensorize(self._graph, queues, device=self.bufs.bar.device)
