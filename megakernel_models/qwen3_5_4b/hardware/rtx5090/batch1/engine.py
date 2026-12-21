"""qwen3_5_4b operator bindings and launch defaults for rtx5090 batch1."""
from pathlib import Path
from megakernel_models.runtime import HybridEngine
from megakernel_models.buffers import Buffers, KVCache
from megakernel_models.qwen3_5_4b.config import QwenDims, check_text_only
from . import buffers, dag
from .instructions import CounterLayout, NUM_PAGES, PAGE_BYTES
from .ops.dispatch import RoleOps
from .ops.events import TIMING_WORDS, PHYSICAL_SM_WORD, SCRATCH_BYTES

DEFAULT_ASSET = Path(__file__).resolve().parent


class MegakernelEngine(HybridEngine):
    hardware = "rtx5090"
    model_name = "qwen3_5_4b"
    default_plan = DEFAULT_ASSET / "plan.json"
    batch = 1
    dimensions = QwenDims
    validate_model = staticmethod(check_text_only)
    strict_weights = True
    buffers, dag = buffers, dag
    counters_type = CounterLayout
    roles = RoleOps
    runtime = dict(page_bytes=PAGE_BYTES, num_pages=NUM_PAGES, max_dynamic_semaphores=12,
                   scratch_bytes=SCRATCH_BYTES, timing_words=TIMING_WORDS, smid_word=PHYSICAL_SM_WORD)

    @classmethod
    def allocate(cls, model, dims, max_seq, device="cuda"):
        storage = buffers.build_buffers(model, dims, max_seq, device)
        if isinstance(storage, Buffers):
            return storage
        # The operator-only ablation shares this engine and owns its KV tensor maps.
        cache = KVCache(storage.k_cache[None], storage.v_cache[None])
        return Buffers(owner=model, cache=cache, **vars(storage), kv_maps=buffers.kv_tensor_maps(storage))
