"""Launch the hand-written CuTe operators on the Hazy latency FIFO ABI."""

from pathlib import Path
from typing import NamedTuple

from megakernel_models.engine import load_model, prefill, split_load_options
from agent.paths import local_runtime

local_runtime()

import cutlass.cute as cute
from cutlass import Float32, Int32
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack
from Megatemplate.hardware import check_current_device, load_hardware
from Megatemplate.instruction import VMConfig, tensorize
from Megatemplate.runtime import MegakernelVM, VMGlobals
from agent.dag import load, load_plan
from megakernel_models.buffers import layer_kv, text_model
from .dag import ATTENTION
from .maps import bind_hf_weights, interleave_rotary, tensor_maps
from .ops.matvec import LlamaOps


class Globals(NamedTuple):
    maps: object
    bar: object
    attn_norm: object
    mlp_norm: object
    final_norm: object
    cos: object
    sin: object
    hidden: object
    q: object
    attn: object
    silu: object
    weight_ptrs: object
    partial: object
    pos: object


class Engine:
    def __init__(self, globs, asset, *, plan=None, timing="off"):
        hw = load_hardware("h100")
        ordinal = globs.logits.device.index if globs.logits.device.index is not None else torch.cuda.current_device()
        check_current_device(hw, ordinal)
        if (
            tuple(globs.k_cache.shape) != (16, 1, 16384, 8, 64)
            or globs.qkv_proj_weights.shape != (16, 3072, 2048)
            or globs.silu_out.numel() != 8192
            or globs.logits.numel() != 128256
            or globs.rms_norm_eps != 1e-5
            or not globs.skip_attn_reduction
        ):
            raise ValueError("Expected the Llama-3.2-1B batch-1 latency tensor layout")
        self.cfg = VMConfig.for_hardware(
            hw,
            consumer_warps=8,
            page_arrivals=16,
            num_pages=3,
            page_bytes=65536,
            scratch_bytes=12288,
            max_dynamic_semaphores=33,
            timing=timing,
        )
        graph = load(asset / "dag.json.xz")
        # Both the original Hazy stream and the partitioned stream use this ABI.
        heads = {}
        for task in graph.tasks:
            if task.opcode == ATTENTION:
                _, layer, head, count, part = task.words
                heads.setdefault((layer, head), []).append((count, part))
        counts = {count for parts in heads.values() for count, _ in parts}
        if len(counts) != 1:
            raise ValueError(
                "Expected one attention partition count throughout the stream"
            )
        partitions = counts.pop()
        expected = [(partitions, p) for p in range(partitions)]
        if (
            partitions not in (1, 4, 8, 12, 16)
            or set(heads) != {(layer, head) for layer in range(16) for head in range(8)}
            or any(sorted(parts) != expected for parts in heads.values())
        ):
            raise ValueError("Incomplete or unsupported attention partitioning")
        vm = MegakernelVM(self.cfg, hw, LlamaOps(partitions), physical_smid=True)
        self.queues = load_plan(plan or asset / "plan.json", graph, workers=132)
        self.instructions = tensorize(
            graph, self.queues, device="cuda", instruction_words=32
        )
        self.timings = torch.full(
            (*self.instructions.shape[:2], 128) if timing != "off" else (1, 1, 128),
            -1,
            dtype=torch.int32,
            device="cuda",
        )
        self.globs = globs
        # Keep the upstream BF16 buffers intact for side-by-side Hazy verification.
        # Accumulate the four partial DOWN projections without BF16 rounding per add.
        self._bound_input = False
        self.residual = torch.empty_like(globs.hidden_states, dtype=torch.float32)
        self.packed_weights, self.maps = tensor_maps(globs, self.residual)
        self.weight_ptrs = torch.tensor(
            [w.data_ptr() for w in self.packed_weights], device=globs.logits.device
        )
        # Each query stores head_dim FP32 numerators, a maximum and a denominator.
        self.partial = torch.empty(
            (8, partitions, 4, 66), device=globs.logits.device, dtype=torch.float32
        )
        buffers = (
            self.maps,
            globs.barriers,
            globs.attn_ln_weights,
            globs.mlp_ln_weights,
            globs.lm_head_norm_weights,
            globs.rope_cos,
            globs.rope_sin,
            self.residual,
            globs.post_ln_rope_q,
            globs.attn_out,
            globs.silu_out,
            self.weight_ptrs,
            self.partial,
        )

        def view(tensor):
            return from_dlpack(tensor.detach(), assumed_align=16)

        self.words_view, self.timings_view = view(self.instructions), view(self.timings)
        self.model_views = Globals(*(view(t.view(-1)) for t in buffers), Int32(0))
        launch = vm.launch_config(132)
        launch.update(max_number_threads=(384, 1, 1), min_blocks_per_mp=1)

        @cute.jit
        def execute(
            words: cute.Tensor,
            timings: cute.Tensor,
            model: Globals,
            stream: cuda.CUstream,
        ):
            vm.kernel(VMGlobals(words, timings), model).launch(**launch, stream=stream)

        self.compiled = cute.compile(
            execute, self.words_view, self.timings_view, self.model_views, self.stream()
        )

    @staticmethod
    def stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def run(self):
        position = self.globs.pos_id
        if not 0 <= position < self.globs.k_cache.shape[2]:
            raise ValueError("Decode position outside the allocated KV cache")
        if not self._bound_input:
            # A caller without bind_prepare supplies the upstream BF16 hidden state.
            self.residual.copy_(self.globs.hidden_states)
        self.compiled(
            self.words_view,
            self.timings_view,
            self.model_views._replace(pos=Int32(position)),
            self.stream(),
        )

    def profile(self):
        if self.cfg.timing == "off":
            raise ValueError(
                "Construct the engine with timing='roles' to capture a role trace"
            )
        self.timings.fill_(-1)
        self.run()
        return self.instructions.cpu(), self.timings.cpu()

    def bind_prepare(self, embedding, token):
        """Bind live token storage to a graph-capturable input preparation kernel."""
        hidden = self.residual
        bars = self.globs.barriers

        def view(tensor):
            return from_dlpack(tensor.detach().reshape(-1), assumed_align=16)

        views = tuple(view(t) for t in (embedding, token, hidden, bars))

        @cute.kernel
        def prepare(
            weights: cute.Tensor,
            ids: cute.Tensor,
            dst: cute.Tensor,
            counters: cute.Tensor,
        ):
            lane, _, _ = cute.arch.thread_idx()
            block, _, _ = cute.arch.block_idx()
            i = block * 128 + lane
            if i < 2048:
                dst[i] = weights[Int32(ids[0]) * 2048 + i].to(Float32)
            if i < counters.shape[0]:
                counters[i] = Int32(0)

        @cute.jit
        def launch(
            weights: cute.Tensor,
            ids: cute.Tensor,
            dst: cute.Tensor,
            counters: cute.Tensor,
            stream: cuda.CUstream,
        ):
            prepare(weights, ids, dst, counters).launch(
                grid=((counters.shape[0] + 127) // 128, 1, 1),
                block=(128, 1, 1),
                stream=stream,
            )

        compiled = cute.compile(launch, *views, self.stream())
        self._bound_input = True
        return lambda: compiled(*views, self.stream())


class MegakernelEngine(Engine):
    """HF prefill and live token decode for the batch-one latency kernel."""
    batch = 1

    @classmethod
    def from_pretrained(cls, model_path, **options):
        load_opts, runtime_opts = split_load_options(options)
        return cls.from_hf(*load_model(model_path, device="cpu", **load_opts), **runtime_opts)

    @classmethod
    @torch.no_grad()
    def from_hf(
        cls,
        model,
        tokenizer,
        *,
        hardware="h100",
        max_seq=16384,
        plan=None,
        timing="off",
        compile=True,
        prefill_chunk=None,
        **runtime,
    ):
        del compile, prefill_chunk
        if hardware != "h100":
            raise ValueError("wrong latency backend")
        buffers = bind_hf_weights(model, max_seq)
        engine = cls(buffers, Path(__file__).parent, plan=plan, timing=timing)
        for key, value in runtime.items():
            if getattr(engine.cfg, key) != value:
                raise ValueError(f"unsupported latency setting {key}={value}")
        engine.model, engine.tokenizer, engine.bufs = model, tokenizer, buffers
        engine.token = torch.zeros((1, 1), device=model.device, dtype=torch.long)
        engine.prepare = engine.bind_prepare(text_model(model).embed_tokens.weight, engine.token)
        # Tensor maps now own packed copies; drop temporary projection stacks.
        for name in ("qkv", "o", "up", "gate", "down"):
            delattr(buffers, name + "_proj_weights")
        return engine

    def close(self):
        """Release packed TMA weight copies, launch views, and KV storage."""
        for attr in (
            "packed_weights", "maps", "weight_ptrs", "partial", "residual",
            "instructions", "timings", "compiled", "words_view", "timings_view",
            "model_views", "globs", "bufs", "token", "prepare",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def prefill(self, prompts):
        if len(prompts) != 1 or not 0 < len(prompts[0]) < self.bufs.cache.capacity:
            raise ValueError("expected one nonempty prompt with capacity for decode")
        length = len(prompts[0])
        cache, token = prefill(self.model, prompts[0])
        keys, values = self.bufs.cache.request(0)
        for index in range(len(keys)):
            key, value = layer_kv(cache, index)
            keys[index, :, :length].copy_(interleave_rotary(key[0]))
            values[index, :, :length].copy_(value[0])
        return [token]

    @torch.inference_mode()
    def step(self, tokens, pos):
        self.globs.pos_id = int(pos)
        self.token.copy_(torch.as_tensor(tokens, device=self.token.device).reshape_as(self.token))
        self.prepare()
        self.run()
        return self.globs.logits.view(1, -1)
