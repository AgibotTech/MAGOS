"""Dense decoder dimensions for llama31_8b."""
from megakernel_models.config import DenseDims


class LlamaDims(DenseDims):
    uses_qk_norm = False
    ties_lm_head = False


Dimensions = LlamaDims
