"""Dense decoder dimensions for llama32_1b."""
from megakernel_models.config import DenseDims


class LlamaDims(DenseDims):
    uses_qk_norm = False
    ties_lm_head = True


Dimensions = LlamaDims
