"""Model-level adapters for the flat and tiled recurrent states."""
from pathlib import Path

from megakernel_models.runtime import HybridEngine
from ...config import QwenDims, check_text_only


class H100Engine(HybridEngine):
    hardware = "h100"
    model_name = "qwen3_8_27b"
    dimensions = QwenDims
    validate_model = staticmethod(check_text_only)
    bounded_launch = True

    @classmethod
    def from_hf(cls, model, tokenizer, *, plan=..., **options):
        if plan is ...:
            plan = Path(__file__).parent / f"batch{cls.batch}" / "plan.json"
        return super().from_hf(model, tokenizer, plan=plan, **options)

    def state_layout(self, state):
        if not self.tiled_state:
            return state
        heads = self.dims.linear_value_heads
        return (state.transpose(-1, -2).reshape(heads, 16, 8, 8, 4, 4)
                .permute(0, 1, 3, 5, 2, 4).reshape(heads, 128, 128))
