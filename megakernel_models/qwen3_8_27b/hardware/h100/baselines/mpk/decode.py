"""One MPK task graph per batch for the dense BF16 Qwen3.8-27B text model."""
from agent.paths import local_runtime

local_runtime()

import torch
import mirage
from mirage.mpk.models.qwen3_5 import rope, transforms
from megakernel_models.qwen3_8_27b.config import QwenDims


class Decode:
    def __init__(self, model, batch, max_context, *, worker_config=None):
        d = self.d = QwenDims.from_hf(model.config)
        self.batch = batch
        self.page = 64
        self.pages_per_row = max_context // self.page + 1
        pages = batch * self.pages_per_row
        self.seq = self.pages_per_row * self.page
        self.tokens = torch.empty((batch, 1), device='cuda', dtype=torch.int64)
        meta = dict(
            tokens=torch.zeros((batch, self.seq), device='cuda', dtype=torch.int64),
            input_tokens=self.tokens, output_tokens=torch.zeros_like(self.tokens),
            step=self.ints(batch), prompt_lengths=self.ints(batch),
            num_new_tokens=self.ints(1),
            qo_indptr_buffer=torch.arange(batch + 1, device='cuda', dtype=torch.int32),
            paged_kv_indptr_buffer=self.ints(batch + 1),
            paged_kv_indices_buffer=self.ints(pages),
            paged_kv_last_page_len_buffer=self.ints(batch),
        )
        workers, schedulers = worker_config or mirage.get_configurations_from_gpu(0)
        params = mirage.PersistentKernel.get_default_init_parameters()
        params.update(mode='online_notoken', num_workers=workers, num_local_schedulers=schedulers,
                      max_seq_length=self.seq, max_num_batched_requests=batch,
                      max_num_batched_tokens=batch, max_num_pages=pages, page_size=self.page,
                      meta_tensors=meta)
        pk = self.pk = mirage.PersistentKernel(**params)
        self.block = (256, 1, 1)
        self.states = {}
        self.kv = {}
        cos, sin = rope.build_cos_sin_table(range(self.seq), d.head_dim, d.rotary_dim,
                                            d.rope_theta, dtype=torch.bfloat16, device='cuda')
        self.cos = self.attach(cos, 'cosine')
        self.sin = self.attach(sin, 'sine')
        scratch = torch.zeros((batch, d.linear_value_heads, d.linear_value_head_dim + 8),
                              device='cuda', dtype=torch.float32)
        self.split_scratch = self.attach(scratch, 'split_scratch')
        h = self.activation(d.hidden, 'embedding')
        pk.embed_layer(self.attach(self.tokens, 'decode_tokens'),
                       self.attach(model.model.embed_tokens.weight, 'embedding_weight'), h,
                       (1, 1, 1), self.block, input_source=1)
        for i, layer in enumerate(model.model.layers):
            name = f'layer_{i}_'
            n = self.norm(h, layer.input_layernorm.weight, name + 'input_norm')
            if layer.block_type == 'linear_attention':
                branch = self.gdn(i, n, layer.linear_attn, name)
                projection = layer.linear_attn.out_proj
            else:
                branch = self.attention(i, n, layer.self_attn, name)
                projection = layer.self_attn.o_proj
            h = self.linear(branch, projection.weight, name + 'out_proj', residual=h)
            mlp_in = self.norm(h, layer.post_attention_layernorm.weight, name + 'post_norm')
            mlp = layer.mlp
            # The SiLU task consumes [gate tile, up tile] at each grid position.
            gate_up = torch.stack((mlp.gate_proj.weight.reshape(-1, 64, d.hidden),
                                   mlp.up_proj.weight.reshape(-1, 64, d.hidden)), dim=1)
            intermediate = self.linear(mlp_in, gate_up.reshape(-1, d.hidden), name + 'gate_up')
            active = self.activation(d.inter, name + 'silu')
            pk.silu_mul_layer(intermediate, active, (d.inter // 64, 1, 1), self.block)
            h = self.linear(active, mlp.down_proj.weight, name + 'down', residual=h)
        h = self.norm(h, model.model.norm.weight, 'final_norm')
        self.logits = torch.empty((batch, d.vocab), device='cuda', dtype=torch.bfloat16)
        self.linear(h, model.lm_head.weight, 'lm_head', output=self.attach(self.logits, 'logits'))

    @staticmethod
    def ints(count):
        return torch.zeros(count, dtype=torch.int32, device='cuda')

    def attach(self, tensor, name):
        return self.pk.attach_input(tensor.contiguous().to('cuda'), name=name)

    def activation(self, width, name):
        return self.pk.new_tensor((self.batch, width), name=name)

    def norm(self, x, weight, name):
        out = self.activation(self.d.hidden, name)
        self.pk.rmsnorm_layer(x, self.attach(transforms.gemma_fold(weight), name + '_weight'),
                              out, (self.batch, 1, 1), self.block)
        return out

    def linear(self, x, weight, name, residual=None, output=None):
        rows = weight.shape[0]
        if output is None:
            output = self.activation(rows, name)
        # Hopper's swapAB kernel accepts up to 64 output rows per tile.
        tile = 64 if rows % 64 == 0 else 32
        assert rows % tile == 0
        grid = (rows // tile, 1, 1)
        w = self.attach(weight, name + '_weight')
        if residual is None:
            self.pk.linear_layer(x, w, output, grid, self.block)
        else:
            self.pk.linear_with_residual_layer(x, w, residual, output, grid, self.block)
        return output

    def gdn(self, index, n, attn, name):
        d, pk = self.d, self.pk
        qkv = self.linear(n, attn.in_proj_qkv.weight, name + 'qkv')
        z = self.linear(n, attn.in_proj_z.weight, name + 'z')
        ba = self.linear(n, transforms.concat_ba(attn.in_proj_b.weight, attn.in_proj_a.weight),
                         name + 'ba')
        conv = torch.empty((self.batch, d.conv_kernel - 1, d.conv_dim),
                           device='cuda', dtype=torch.bfloat16)
        state = torch.empty((self.batch, d.linear_value_heads, d.linear_value_head_dim,
                             d.linear_key_head_dim), dtype=torch.float32, device='cuda')
        self.states[index] = (conv, state)
        filtered = self.activation(d.conv_dim, name + 'filtered')
        pk.gdn_conv1d_layer(qkv, self.attach(transforms.conv1d_weight(attn.conv1d.weight),
                                             name + 'filter'),
                            self.attach(conv, name + 'conv_state'), filtered,
                            (self.batch, d.conv_dim // 256, 1), self.block)
        out = self.activation(d.linear_value_dim, name + 'gdn_output')
        pk.gdn_recurrent_layer(
            filtered, ba, self.attach(transforms.pack_alog_dtbias(attn.A_log, attn.dt_bias),
                                      name + 'decay'), self.attach(state, name + 'state'),
            z, self.attach(transforms.no_fold_norm(attn.norm.weight), name + 'gated_norm'),
            out, self.split_scratch, d.linear_key_heads, (d.linear_value_heads, self.batch, 1),
            self.block)
        return out

    def attention(self, index, n, attn, name):
        d = self.d
        q = rope.permute_q_gate_rows(attn.q_proj.weight, d.heads, d.head_dim, d.rotary_dim)
        k = attn.k_proj.weight.reshape(d.kv_heads, d.head_dim, d.hidden)
        k = rope.permute_head_dim(k, 1, d.head_dim, d.rotary_dim).reshape(-1, d.hidden)
        fused = transforms.fuse_qkvg(q, k, attn.v_proj.weight, d.kv_heads)
        qkvg = self.linear(n, fused, name + 'qkvg')
        shape = (self.batch * self.pages_per_row, self.page, d.kv_heads, d.head_dim)
        key = torch.empty(shape, dtype=torch.bfloat16, device='cuda')
        value = torch.empty_like(key)
        self.kv[index] = (key, value)
        out = self.activation(d.q_dim, name + 'attention')
        qw = rope.permute_head_dim(transforms.gemma_fold(attn.q_norm.weight))
        kw = rope.permute_head_dim(transforms.gemma_fold(attn.k_norm.weight))
        self.pk.paged_attention_layer(qkvg, self.attach(key, name + 'keys'),
                                      self.attach(value, name + 'values'),
                                      self.attach(qw, name + 'q_norm'),
                                      self.attach(kw, name + 'k_norm'), self.cos, self.sin,
                                      out, (self.batch, d.kv_heads, 1), self.block,
                                      attn_output_gate=True, max_tokens_per_pass=1)
        return out

    def set_context(self, context, tokens, histories):
        meta = self.pk.meta_tensors
        meta['step'].fill_(context)
        pages = context // self.page + 1
        meta['paged_kv_indptr_buffer'].copy_(meta['qo_indptr_buffer'] * pages)
        meta['paged_kv_last_page_len_buffer'].fill_(context % self.page + 1)
        indices = torch.arange(self.batch * self.pages_per_row, device='cuda', dtype=torch.int32)
        live = indices.reshape(self.batch, -1)[:, :pages].reshape(-1)
        meta['paged_kv_indices_buffer'][:live.numel()].copy_(live)
        self.tokens.copy_(torch.as_tensor(tokens, device='cuda').reshape(self.batch, 1))
        for req, layers in enumerate(histories):
            for i, (a, b) in enumerate(layers):
                if i in self.states:
                    conv, state = self.states[i]
                    conv[req].copy_(a)
                    state[req].copy_(b)
                else:
                    key, value = self.kv[i]
                    for dst, src in ((key, a), (value, b)):
                        dst.view(self.batch, self.seq, *dst.shape[2:])[req, :context].copy_(src)
