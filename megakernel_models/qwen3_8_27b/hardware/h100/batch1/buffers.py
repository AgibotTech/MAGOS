"""Batch-one projection layout for page-local vector loads."""
import torch

from megakernel_models.buffers import Buffers, KVCache, hybrid_state, rope_tables, text_model
from ....config import QwenDims
from . import page_layout as pages


def reorder_page_rows(values, rows_per_page, *, inverse=False):
    """Rotate each row's eight 16-byte atoms inside a K64 slab."""
    width = values.shape[-1]
    packed = []
    for page, group in enumerate(values.split(rows_per_page, dim=-2)):
        rows = group.shape[-2]
        row = torch.arange(page * rows_per_page, page * rows_per_page + rows, device=values.device)
        atom = torch.arange(8, device=values.device)
        shift = row if inverse else -row
        index = ((atom[None, :] + shift[:, None]) % 8).unsqueeze(-1)
        if inverse:
            slab = group.reshape(*group.shape[:-2], width // 64, rows, 8, 8)
            transformed = slab.gather(-2, index.expand_as(slab)).transpose(-4, -3)
        else:
            slab = group.reshape(*group.shape[:-2], rows, width // 64, 8, 8).transpose(-4, -3)
            transformed = slab.gather(-2, index.expand_as(slab))
        packed.append(transformed.reshape_as(group))
    return torch.cat(packed, dim=-2)


class DownWeightLayout(torch.nn.Module):
    """Page-order five full K banks per stripe, followed by the three compact tails."""
    def right_inverse(self, weight):
        banks, tails = [], []
        for stripe in weight.split(5888, dim=1):
            full = stripe[:, :5120].reshape(-1, 32, 5, 1024).permute(2, 0, 1, 3)
            banks.append(reorder_page_rows(full, pages.FULL_ROWS).flatten())
            tail = stripe[:, 5120:].reshape(-1, 32, stripe.size(1) - 5120)
            tails.append(reorder_page_rows(tail, pages.PAGE_ELEMENTS // tail.size(-1)).flatten())
        return torch.cat(banks + tails)

    def forward(self, storage):
        rows = 5120
        banks, tails = storage.split((15 * rows * 1024, rows * 2048))
        full = banks.view(3, 5, rows // 32, 32, 1024)
        pieces = []
        for stripe, tail in enumerate(tails.split((rows * 768, rows * 768, rows * 512))):
            tail = tail.view(rows // 32, 32, -1)
            body = reorder_page_rows(full[stripe], pages.FULL_ROWS, inverse=True)
            pieces.extend((body.permute(1, 2, 0, 3).reshape(rows, 5120),
                           reorder_page_rows(tail, pages.PAGE_ELEMENTS // tail.size(-1), inverse=True).view(rows, -1)))
        return torch.cat(pieces, dim=1)


class LinearInputWeights(torch.nn.Module):
    """HF view of the Q/K/V or Z rows in a shared BF16 GDN projection weight."""
    def __init__(self, is_z):
        super().__init__()
        self.is_z = is_z

    def indices(self, device):
        # Each of the 16 key heads has 4 Q, 4 K and 12 interleaved V/Z tile pairs.
        head = torch.arange(16, device=device)[:, None] * 32
        q = head + torch.arange(4, device=device)
        v = head + 8 + 2 * torch.arange(12, device=device)
        if self.is_z:
            return (v + 1).flatten()
        return torch.cat((q.flatten(), (q + 4).flatten(), v.flatten()))

    def forward(self, storage):
        tiles = self.indices(storage.device)
        packed = storage[tiles // 32, :, tiles % 32]
        rows = reorder_page_rows(packed, 4, inverse=True)
        return rows.transpose(1, 2).reshape(-1, 5120)


def pack_linear_inputs(attention):
    from torch.nn.utils import parametrize

    modules = (attention.in_proj_qkv, attention.in_proj_z)
    if not parametrize.is_parametrized(modules[0], 'weight'):
        layouts = (LinearInputWeights(False), LinearInputWeights(True))
        packed = modules[0].weight.new_empty((16, 5, 32, 32, 1024))
        for module, layout in zip(modules, layouts):
            tiles = module.weight.reshape(-1, 32, 5, 1024).transpose(1, 2)
            indices = layout.indices(tiles.device)
            packed[indices // 32, :, indices % 32] = reorder_page_rows(tiles, 4)
        # One parameter owns the packed allocation. Both eager projections expose
        # their original checkpoint row order, and decode reads the same storage.
        shared = torch.nn.Parameter(packed, requires_grad=modules[0].weight.requires_grad)
        for module, layout in zip(modules, layouts):
            parametrize.register_parametrization(module, 'weight', layout, unsafe=True)
            module.parametrizations.weight.original = shared
    return modules[0].parametrizations.weight.original


def unpack_linear_inputs(attention):
    """Restore in_proj_qkv and in_proj_z without mutating their shared packed storage."""
    from torch.nn.utils import parametrize

    modules = (attention.in_proj_qkv, attention.in_proj_z)
    if not any(parametrize.is_parametrized(m, 'weight') for m in modules):
        return
    unpacked = [m.weight.detach().clone() for m in modules]
    for module, weight in zip(modules, unpacked):
        if parametrize.is_parametrized(module, 'weight'):
            parametrize.remove_parametrizations(module, 'weight', leave_parametrized=False)
        module.weight = torch.nn.Parameter(weight, requires_grad=False)


class DenseWindowWeights(torch.nn.Module):
    def right_inverse(self, rows):
        out = rows.new_empty(rows.shape)
        flat = out.view(-1)
        offset = 0
        for group in rows.reshape(-1, 32, 5, 1024).split(16):
            chunk = reorder_page_rows(group.permute(2, 0, 1, 3), 4).flatten()
            flat[offset:offset + chunk.numel()] = chunk
            offset += chunk.numel()
        return out

    def forward(self, storage):
        out = storage.new_empty(storage.shape)
        offset = 0
        for group in storage.reshape(-1, 32, 5120).split(16):
            packed = group.reshape(5, -1, 32, 1024)
            chunk = reorder_page_rows(packed, 4, inverse=True).permute(1, 2, 0, 3).reshape(-1, 5120)
            out[offset:offset + chunk.shape[0]] = chunk
            offset += chunk.shape[0]
        return out


class UpGateWeightLayout(torch.nn.Module):
    def right_inverse(self, weight):
        tiles = weight.view(-1, 16, 5, 1024).permute(2, 0, 1, 3)
        return reorder_page_rows(tiles, pages.FULL_ROWS)

    def forward(self, storage):
        tiles = reorder_page_rows(storage, pages.FULL_ROWS, inverse=True)
        return tiles.permute(1, 2, 0, 3).reshape(-1, 5120)


class OutputWeightWindows(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        regions = pages.LINEAR_OUTPUT_REGIONS if linear else pages.ATTENTION_OUTPUT_REGIONS
        self.regions = [(first, end, splits) for splits, first, end in regions]

    def right_inverse(self, matrix):
        rows = matrix.view(160,32,6144)
        packed = []
        for begin,end,splits in self.regions:
            for chunk in rows[begin:end].split(6144//splits,dim=-1):
                for tile in chunk.split(1024,dim=-1):
                    packed.append(reorder_page_rows(tile,4).flatten())
        return torch.cat(packed)

    def forward(self, storage):
        offset = 0
        rows = []
        for begin,end,splits in self.regions:
            parts = []
            for chunk in range(splits):
                for k in range(0,6144//splits,1024):
                    width = min(1024,6144//splits-k)
                    length = (end-begin)*32*width
                    bank = storage[offset:offset+length].view(end-begin,32,width)
                    parts.append(reorder_page_rows(bank,4,inverse=True))
                    offset += length
            rows.append(torch.cat(parts,dim=-1))
        return torch.cat(rows).reshape(5120,6144)


def unpack_batch1_weights(model, dims: QwenDims):
    """Restore row-major HF weights after batch-one page-window packing."""
    from torch.nn.utils import parametrize

    text = text_model(model)
    for index in dims.linear_layers:
        unpack_linear_inputs(text.layers[index].linear_attn)
    for index, layer in enumerate(text.layers):
        for name in ('down_proj', 'gate_proj', 'up_proj'):
            module = getattr(layer.mlp, name)
            if parametrize.is_parametrized(module, 'weight'):
                parametrize.remove_parametrizations(module, 'weight', leave_parametrized=True)
        out_mod = layer.linear_attn.out_proj if index in dims.linear_layers else layer.self_attn.o_proj
        if parametrize.is_parametrized(out_mod, 'weight'):
            parametrize.remove_parametrizations(out_mod, 'weight', leave_parametrized=True)
        if index in dims.full_layers and parametrize.is_parametrized(layer.self_attn.q_proj, 'weight'):
            parametrize.remove_parametrizations(layer.self_attn.q_proj, 'weight', leave_parametrized=True)
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if parametrize.is_parametrized(model.lm_head, 'weight'):
        parametrize.remove_parametrizations(model.lm_head, 'weight', leave_parametrized=True)


@torch.no_grad()
def build_buffers(model, dims: QwenDims, max_seq: int, device='cuda') -> Buffers:
    from torch.nn.utils import parametrize
    from ..weights import DOWN, GATE, UP, LIN_QKV, LIN_Z, parameter_addresses
    from .instructions import BATCH, DOWN_CHUNKS, CounterLayout, partial_stride, LINEAR_OUTPUT_GROUPS
    dev = torch.device(device)
    model.to(dev)
    text = text_model(model)
    # The HF module owns the physical storage. Its parametrization reconstructs
    # the original matrix for eager HF calls. Decode reads the same bytes directly.
    projections = ((DOWN, 'down_proj', DownWeightLayout),
                   (GATE, 'gate_proj', UpGateWeightLayout), (UP, 'up_proj', UpGateWeightLayout))
    storage = {}
    for slot, name, layout in projections:
        for index, layer in enumerate(text.layers):
            linear = getattr(layer.mlp, name)
            if not parametrize.is_parametrized(linear, 'weight'):
                parametrize.register_parametrization(linear, 'weight', layout(), unsafe=True)
            storage[index, slot] = linear.parametrizations.weight.original
    for index in dims.linear_layers:
        joined = pack_linear_inputs(text.layers[index].linear_attn)
        storage[index, LIN_QKV] = joined
        storage[index, LIN_Z] = joined
    from ..weights import O, LIN_OUT
    for index,layer in enumerate(text.layers):
        linear = index in dims.linear_layers
        module = layer.linear_attn.out_proj if linear else layer.self_attn.o_proj
        if not parametrize.is_parametrized(module,'weight'):
            parametrize.register_parametrization(module,'weight',OutputWeightWindows(linear),unsafe=True)
        storage[index,LIN_OUT if linear else O] = module.parametrizations.weight.original
    from ..weights import Q
    for index in dims.full_layers:
        module=text.layers[index].self_attn.q_proj
        if not parametrize.is_parametrized(module,'weight'):
            parametrize.register_parametrization(module,'weight',DenseWindowWeights(),unsafe=True)
        storage[index,Q]=module.parametrizations.weight.original
    if not parametrize.is_parametrized(model.lm_head,'weight'):
        parametrize.register_parametrization(model.lm_head,'weight',DenseWindowWeights(),unsafe=True)
    addresses = parameter_addresses(text.layers, dev, storage=storage)
    cos, sin = rope_tables(text, dims, max_seq, dev, multimodal=True)
    kv = KVCache.allocate(BATCH, len(dims.full_layers), dims.kv_heads, max_seq, dims.head_dim, dev, padding=8)
    state = hybrid_state(dims, dev, batch=BATCH, kv=kv, pitch=dims.linear_value_head_dim + 8,
                         down_chunks=DOWN_CHUNKS, mix_chunks=LINEAR_OUTPUT_GROUPS,
                         counters=CounterLayout(dims), partitions=128, partial_stride=partial_stride(dims))
    return Buffers(
        owner=model,
        cleanup=[lambda: unpack_batch1_weights(model, dims)],
        weight_addresses=addresses,
        w_lm=model.lm_head.parametrizations.weight.original.data,
        ln_final=text.norm.weight.detach(),
        rope_cos=cos,
        rope_sin=sin,
        **state,
    )
