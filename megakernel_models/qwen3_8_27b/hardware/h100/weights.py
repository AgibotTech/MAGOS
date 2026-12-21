"""Layer-indexed addresses of the HF parameters used by single-H100 decode."""
import torch
from torch.nn.utils import parametrize

PARAMETERS = (
    'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
    'self_attn.o_proj.weight', 'self_attn.q_norm.weight', 'self_attn.k_norm.weight',
    'linear_attn.in_proj_qkv.weight', 'linear_attn.in_proj_z.weight',
    'linear_attn.in_proj_b.weight', 'linear_attn.in_proj_a.weight',
    'linear_attn.out_proj.weight', 'linear_attn.conv1d.weight', 'linear_attn.norm.weight',
    'linear_attn.A_log', 'linear_attn.dt_bias', 'mlp.gate_proj.weight',
    'mlp.up_proj.weight', 'mlp.down_proj.weight', 'input_layernorm.weight',
    'post_attention_layernorm.weight',
)
(Q, K, V, O, Q_NORM, K_NORM, LIN_QKV, LIN_Z, LIN_B, LIN_A, LIN_OUT,
 CONV, LIN_NORM, A_LOG, DT_BIAS, GATE, UP, DOWN, ATTN_NORM, MLP_NORM) = range(len(PARAMETERS))


def parameter_addresses(layers, device, *, storage=None):
    """Resolve physical BF16 tensors, including optional backend-owned layouts."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    rows = []
    for index, layer in enumerate(layers):
        row = []
        for slot, path in enumerate(PARAMETERS):
            if not hasattr(layer, path.split('.')[0]):
                row.append(0)  # This projection belongs to the other layer type.
                continue
            tensor = storage.get((index, slot)) if storage is not None else None
            if tensor is None:
                tensor = layer.get_parameter(path)
            if not (tensor.is_cuda and tensor.device == device and tensor.is_contiguous() and tensor.dtype == torch.bfloat16):
                raise ValueError(f'{path} must be a contiguous CUDA BF16 checkpoint tensor')
            row.append(tensor.data_ptr())
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64, device=device)


class WarpTileLayout(torch.nn.Module):
    def right_inverse(self, matrix):
        rows, cols = matrix.shape
        if rows % 16 or cols % 8:
            raise ValueError(
                f"projection shape {matrix.shape} cannot be tiled by (16, 8)"
            )
        return (
            matrix.view(rows // 16, 16, cols // 8, 8)
            .transpose(1, 2)
            .reshape(rows, cols)
        )

    def forward(self, packed):
        rows, cols = packed.shape
        return (
            packed.view(rows // 16, cols // 8, 16, 8)
            .transpose(1, 2)
            .reshape(rows, cols)
        )


class BankClusterLayout(torch.nn.Module):
    """Place the same K stripe of consecutive M16 tiles next to each other."""

    def __init__(self, stripe_k=64):
        super().__init__()
        self.stripe_k = stripe_k

    @staticmethod
    def group_count(rows):
        groups = 64 if rows % 1024 == 0 else 32
        if rows % (16 * groups):
            raise ValueError(f"unsupported projection row count {rows}")
        return groups

    def right_inverse(self, matrix):
        rows, cols = matrix.shape
        groups = self.group_count(rows)
        return (
            matrix.reshape(rows // (16 * groups), groups, 16, cols // self.stripe_k, self.stripe_k // 8, 8)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(rows, cols)
        )

    def forward(self, packed):
        rows, cols = packed.shape
        groups = self.group_count(rows)
        return (
            packed.reshape(rows // (16 * groups), cols // self.stripe_k, groups, self.stripe_k // 8, 16, 8)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(rows, cols)
        )


def pack_weights(layers, lm_head, stripe_k):
    def pack(module, layout):
        if not parametrize.is_parametrized(module, "weight"):
            packing = layout(stripe_k) if layout is BankClusterLayout else layout()
            parametrize.register_parametrization(module, "weight", packing, unsafe=True)
        layouts = module.parametrizations.weight
        if len(layouts) != 1 or type(layouts[0]) is not layout:
            raise ValueError("projection already has an incompatible weight parametrization")
        if layout is BankClusterLayout and layouts[0].stripe_k != stripe_k:
            raise ValueError("projection already uses a different stripe width")
        return layouts.original

    simple = (K, V, LIN_B, LIN_A)
    clustered = (Q, O, LIN_QKV, LIN_Z,
                 LIN_OUT, GATE, UP, DOWN)
    storage = {}
    for index, layer in enumerate(layers):
        for slot in simple + clustered:
            owner, name, _ = PARAMETERS[slot].split(".")
            if hasattr(layer, owner):
                layout = WarpTileLayout if slot in simple else BankClusterLayout
                storage[index, slot] = pack(getattr(getattr(layer, owner), name), layout)
    return storage, pack(lm_head, BankClusterLayout)


def unpack_weights(layers, lm_head):
    """Restore row-major HF weights layer-by-layer and drop packing parametrizations."""
    packed_slots = (K, V, LIN_B, LIN_A, Q, O, LIN_QKV, LIN_Z, LIN_OUT, GATE, UP, DOWN)
    for layer in layers:
        for slot in packed_slots:
            owner, name, _ = PARAMETERS[slot].split(".")
            if hasattr(layer, owner):
                module = getattr(getattr(layer, owner), name)
                if parametrize.is_parametrized(module, "weight"):
                    parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if parametrize.is_parametrized(lm_head, "weight"):
        parametrize.remove_parametrizations(lm_head, "weight", leave_parametrized=True)
