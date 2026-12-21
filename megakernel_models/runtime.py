"""Bind HF weights, prepare worker queues, and launch the CuTe decode kernel."""
from types import SimpleNamespace

import torch
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack

from agent.dag import load_plan, round_robin, validate
from .buffers import text_model
from .config import model_dimensions
from .engine import load_model, prefill, prefill_shared, split_load_options
from Megatemplate import timing_schema as tm
from Megatemplate.hardware import load_hardware, check_current_device
from Megatemplate.instruction import LaunchViews, VMConfig, tensorize
from Megatemplate.runtime import MegakernelVM, VMGlobals


class DecodeEngine:
    validate_model = None
    strict_weights = False
    default_plan = None
    max_seq = 8256
    bounded_launch = False
    prefetch = None
    always_prefetch_vm = False

    @classmethod
    def from_pretrained(cls, model_path=None, **options):
        load_opts, runtime_opts = split_load_options(options)
        model, tokenizer = load_model(
            model_path or cls.model_name,
            device="cpu",
            validate=cls.validate_model,
            strict=cls.strict_weights,
            **load_opts,
        )
        return cls.from_hf(model, tokenizer, **runtime_opts)

    @classmethod
    def from_hf(cls, model, tokenizer, *, hardware=None, plan=..., max_seq=None, compile=True, **options):
        hw = load_hardware(hardware or cls.hardware)
        if hw.name != cls.hardware:
            raise ValueError(f"{cls.__name__} expects {cls.hardware}")
        check_current_device(hw, torch.cuda.current_device())
        if cls.validate_model:
            cls.validate_model(model.config)
        dims = cls.dimensions.from_hf(model.config)
        expected = model_dimensions(cls.model_name)
        if dims != expected:
            raise ValueError(f"checkpoint dimensions differ from {cls.model_name}")
        capacity = cls.max_seq if max_seq is None else max_seq
        if capacity < 1:
            raise ValueError("max_seq must be positive")
        bufs = cls.allocate(model, dims, capacity)
        engine = cls(bufs, dims, text_model(model).embed_tokens.weight, hw=hw, **options)
        engine.model, engine.tokenizer = model, tokenizer
        if plan is ...:
            plan = cls.default_plan
        if plan is not None:
            engine.use_plan(path=plan)
        if compile:
            engine.compile()
        return engine

    def __init__(self, bufs, dims, embed, hw=None, *, prefetch_depth=0, prefetch_opcodes=None,
                 prefill_chunk=None, **overrides):
        self.prefill_chunk = prefill_chunk
        self.hw = hw if hasattr(hw, "device") else load_hardware(hw or self.hardware)
        self.cfg = VMConfig.for_hardware(self.hw, **(self.runtime | overrides))
        if self.cfg.page_arrivals != self.cfg.consumer_warps:
            raise ValueError("these operators release each page once per consumer warp")
        self.bufs, self.dims, self.embed = bufs, dims, embed
        self.n_sm = self.hw.device.sm_count
        self.counters = self.counters_type(dims)
        if bufs.bar.numel() != self.counters.size:
            raise ValueError("buffers and instruction counter layout differ")
        roles = self.roles(self.cfg, dims)
        if self.always_prefetch_vm or prefetch_depth:
            if not self.prefetch:
                raise ValueError("backend does not implement prefetch")
            vm, weights = self.prefetch
            params = {} if prefetch_opcodes is None else dict(opcodes=tuple(prefetch_opcodes))
            self.vm = vm(self.cfg, self.hw, roles, pf=weights(dims, **params), depth=prefetch_depth)
        else:
            self.vm = MegakernelVM(self.cfg, self.hw, roles)
        self.globals = bufs.to_cute()
        self._graph = self.dag.build_graph(dims)
        self._compiled = self._step_queues = None
        self._plan_source = "round-robin"
        self._bindings = LaunchViews(self._view)
        self._no_timings = torch.zeros(1, 1, self.cfg.timing_words, dtype=torch.int32, device=bufs.bar.device)

    def compile(self):
        Globals = type(self.globals)
        vm, launch = self.vm, self.vm.launch_config(self.n_sm)
        if self.bounded_launch:
            launch.update(max_number_threads=(self.cfg.threads, 1, 1), min_blocks_per_mp=1)

        @cute.jit
        def run(instructions: cute.Tensor, timings: cute.Tensor, model: Globals, stream: cuda.CUstream):
            vm.kernel(VMGlobals(instructions, timings), model).launch(**launch, stream=stream)

        queues = torch.zeros(self.n_sm, 1, self.cfg.instruction_words, dtype=torch.int32, device=self.bufs.bar.device)
        self._compiled = cute.compile(run, self._view(queues), self._view(self._no_timings), self.globals, self._stream())
        return self

    def step_instructions(self):
        return self.dag.build_instructions(self.dims)

    def encode_queues(self, queues):
        return tensorize(self._graph, queues, device=self.bufs.bar.device, instruction_words=self.cfg.instruction_words)

    @staticmethod
    def _view(tensor):
        return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic()

    @staticmethod
    def _stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def graph(self):
        return self._graph

    def use_plan(self, path=None, queues=None):
        """Load JSON queues or task-ID lists. No arguments restores round-robin."""
        if path is not None and queues is not None:
            raise ValueError('pass a file or queues, not both')
        if path is not None:
            queues = load_plan(path, self._graph, workers=self.n_sm)
            self._plan_source = str(path)
        elif queues is None:
            queues = round_robin(self._graph, self.n_sm)
            self._plan_source = 'round-robin'
        else:
            if len(queues) != self.n_sm:
                raise ValueError('plan worker count differs from runtime')
            validate(self._graph, queues)
            self._plan_source = 'explicit queues'
        self._step_queues = self.encode_queues(queues)
        return self

    @property
    def plan_source(self):
        return self._plan_source

    def queues(self, queues=None):
        if isinstance(queues, torch.Tensor):
            if queues.ndim != 3 or queues.shape[0] != self.n_sm or queues.shape[2] < self.cfg.instruction_words:
                raise ValueError("queue tensor must match worker count and contain complete records")
            return queues
        if queues is not None:
            if len(queues) != self.n_sm:
                raise ValueError('plan worker count differs from runtime')
            validate(self._graph, queues)
            return self.encode_queues(queues)
        if self._step_queues is None:
            self.use_plan()
        return self._step_queues

    def prepare(self, queues=None, timings=None):
        """Prepare compilation and DLPack views outside CUDA graph capture."""
        capturing = torch.cuda.is_current_stream_capturing()
        if self._compiled is None:
            if capturing:
                raise RuntimeError('compile/prepare the engine before CUDA graph capture')
            self.compile()
        if capturing and not isinstance(queues, torch.Tensor) and (queues is not None or self._step_queues is None):
            raise RuntimeError('encode queues with engine.prepare() before CUDA graph capture')
        queues = self.queues(queues)
        if timings is None:
            if self.cfg.timing != tm.OFF:
                raise ValueError('instrumented engine requires profile() or a timing tensor')
            timings = self._no_timings
        self._bindings.prepare(queues, timings, capturing=capturing)
        return queues

    def run(self, queues=None, timings=None):
        """Reset the counters and launch one decode."""
        self.prepare(queues, timings)
        queue_view, timing_view = self._bindings.views
        self.bufs.bar.zero_()
        self._compiled(queue_view, timing_view, self.globals, self._stream())

    def profile(self, queues=None):
        queues = self.queues(queues)
        timings = torch.full((*queues.shape[:2], self.cfg.timing_words), -1,
                             dtype=torch.int32, device=queues.device)
        self.run(queues, timings)
        torch.cuda.synchronize()
        return queues.cpu(), timings.cpu()

    @torch.inference_mode()
    def prefill(self, prompts, *, chunk=None):
        """Set the HF prefix for each request, returning its greedy token."""
        if len(prompts) != self.batch:
            raise ValueError(f"expected {self.batch} prompts")
        if any(not len(row) or len(row) >= self.bufs.cache.capacity for row in prompts):
            raise ValueError("each prompt must leave room for decode")
        if chunk is None:
            chunk = self.prefill_chunk
        return [self._prefill_one(i, row, chunk) for i, row in enumerate(prompts)]

    def request_buffers(self, request):
        k, v = self.bufs.request_kv(request)
        return SimpleNamespace(k_cache=k, v_cache=v, pos=self.bufs.pos[request:request + 1])

    def stage(self, tokens, positions):
        """Gather the next embeddings and set one KV write position per request."""
        device = self.bufs.hidden.device
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=device)
        if not isinstance(positions, torch.Tensor):
            values = [positions] if isinstance(positions, int) else positions
            if any(p < 0 or p >= self.bufs.max_seq for p in values):
                raise ValueError("decode position outside the KV cache")
        elif not torch.cuda.is_current_stream_capturing() and (
                int(positions.min()) < 0 or int(positions.max()) >= self.bufs.max_seq):
            raise ValueError("decode position outside the KV cache")
        positions = torch.as_tensor(positions, dtype=torch.int32, device=device)
        if tokens.ndim == 0:
            tokens = tokens.expand(self.batch)
        if positions.ndim == 0:
            positions = positions.expand(self.batch)
        if tokens.shape != (self.batch,) or positions.shape != (self.batch,):
            raise ValueError(f"expected {self.batch} tokens and positions")
        self.bufs.hidden.copy_(self.embed[tokens].view_as(self.bufs.hidden))
        self.bufs.pos.copy_(positions)

    @torch.inference_mode()
    def step(self, tokens, pos):
        """Decode one step. The logits view is reused by the next launch."""
        self.stage(tokens, pos)
        if self.cfg.timing == tm.OFF:
            self.run()
        else:
            self.profile()
        logits = self.bufs.logits
        scalar = isinstance(tokens, int) or getattr(tokens, "ndim", None) == 0
        return logits[0] if self.batch == 1 and logits.ndim == 2 and scalar else logits

    def close(self):
        """Release compiled launch state, buffers, and reversible weight hooks."""
        self._compiled = self._step_queues = self.globals = None
        self._no_timings = self._bindings = None
        if self.bufs is not None:
            self.bufs.close()
            self.bufs = None
        self.embed = None


class DenseEngine(DecodeEngine):
    @classmethod
    def allocate(cls, model, dims, max_seq, device="cuda"):
        return cls.layout.build(model, dims, max_seq, cls.instructions, device)

    def _prefill_one(self, request, row, chunk):
        return prefill_shared(self.model, self.request_buffers(request), row, chunk=chunk)


class HybridEngine(DecodeEngine):
    @classmethod
    def allocate(cls, model, dims, max_seq, device="cuda"):
        return cls.buffers.build_buffers(model, dims, max_seq, device)

    def _prefill_one(self, request, row, chunk):
        if chunk is not None:
            raise ValueError("hybrid prefill requires a complete prompt")
        cache, token = prefill(self.model, row)
        self._sync_one(request, cache)
        return token

    def sync_state(self, caches):
        caches = list(caches) if isinstance(caches, (list, tuple)) else [caches]
        if len(caches) != self.batch:
            raise ValueError(f"expected {self.batch} caches")
        for request, cache in enumerate(caches):
            self._sync_one(request, cache)
        return self

    @torch.inference_mode()
    def _sync_one(self, request, cache):
        k, v = self.bufs.request_kv(request)
        for slot, layer in enumerate(self.dims.full_layers):
            state = cache.layers[layer]
            n = state.keys.shape[2]
            if n > k.shape[2]:
                raise ValueError("prefill exceeds KV capacity")
            for dst, src in ((k, state.keys), (v, state.values)):
                dst[slot, :, :n].copy_(src[0])
                dst[slot, :, n:n + 1].zero_()
        conv, rec = self.bufs.conv_state, self.bufs.rec_state
        conv = conv.view(self.batch, len(self.dims.linear_layers), *conv.shape[-2:])[request]
        rec = rec.view(self.batch, len(self.dims.linear_layers), *rec.shape[-3:])[request]
        for slot, layer in enumerate(self.dims.linear_layers):
            state = cache.layers[layer]
            conv[slot].copy_(state.conv_states[0][0])
            rec[slot].copy_(self.state_layout(state.recurrent_states[0][0]))
        return self

    def state_layout(self, state):
        return state
