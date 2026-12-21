"""BF16 rounding for full attention, linear attention and the MLP."""
from cutlass import BFloat16, Float32


def round_bf16(x):
    return x.to(BFloat16).to(Float32)


# The archived operator-only variant imports this name through a relative link.
_bf = round_bf16
