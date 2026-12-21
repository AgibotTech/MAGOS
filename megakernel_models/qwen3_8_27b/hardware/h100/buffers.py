"""KV strides and packed projection views for the batched operators."""
import torch

from megakernel_models.buffers import Buffers, KVCache, hybrid_state, rope_tables, text_model
from ...config import QwenDims
from .weights import pack_weights, parameter_addresses, unpack_weights


class BatchedBuffers:
    def __init__(self, layout, *, tiled):
        self.layout = layout
        self.tiled = tiled

    @torch.no_grad()
    def build_buffers(self, model, dims: QwenDims, max_seq: int, device='cuda') -> Buffers:
        layout = self.layout
        batch = layout.BATCH
        dev = torch.device(device)
        model.to(dev)
        text = text_model(model)
        storage, lm = pack_weights(text.layers, model.lm_head, layout.WEIGHT_STRIPE_K)
        addresses = parameter_addresses(text.layers, dev, storage=storage)
        D, F = dims.head_dim, len(dims.full_layers)
        cos, sin = rope_tables(text, dims, max_seq, dev, multimodal=True)

        kv = KVCache.allocate(batch, F, dims.kv_heads, max_seq, D, dev,
                              padding=0 if self.tiled else 8,
                              pair_pitch=layout.KV_PAIR_PITCH if self.tiled else None)
        state = hybrid_state(dims, dev, batch=batch, kv=kv, pitch=layout.STATE_PITCH,
                             down_chunks=layout.DOWN_CHUNKS, mix_chunks=max(layout.OPROJ_CHUNKS, layout.LIN_OUT_CHUNKS),
                             counters=layout.CounterLayout(dims), partitions=128, partial_stride=layout.partial_stride(dims),
                             normalized=True, tile=8 if self.tiled else 1)
        return Buffers(
            owner=model,
            cleanup=[lambda: unpack_weights(text.layers, model.lm_head)],
            weight_addresses=addresses,
            w_lm=lm.detach(),
            ln_final=text.norm.weight.detach(),
            rope_cos=cos,
            rope_sin=sin,
            **state,
        )
