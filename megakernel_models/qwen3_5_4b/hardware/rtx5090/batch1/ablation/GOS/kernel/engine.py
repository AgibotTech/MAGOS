"""Qwen3.5-4B batch-one persistent decode on RTX 5090.

The current Megatemplate VM owns queue fetch, two instruction slots and phased
page handoff. Numerical roles implement all 32 text layers and full logits.
"""
from pathlib import Path

from agent.paths import local_runtime
local_runtime()
import torch
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack

from Megatemplate import timing as tm
from Megatemplate.hardware import load_hardware, check_current_device
from agent.dag import load_plan, round_robin, validate
from Megatemplate.instruction import LaunchViews, VMConfig, tensorize
from Megatemplate.runtime import VMGlobals
from megakernel_models.qwen3_5_4b.config import QwenDims
from Megatemplate.runtime import MegakernelVM
from .buffers import QwenBuffers, QwenGlobals, build_buffers, to_cute
from .dag import build_graph, build_instructions
from .instructions import CounterLayout, NUM_PAGES, PAGE_BYTES
from .ops.dispatch import RoleOps
from .ops.events import TIMING_WORDS, PHYSICAL_SM_WORD, SCRATCH_BYTES

DEFAULT_MODEL = 'qwen3_5_4b'
DEFAULT_ASSET = Path(__file__).resolve().parents[1] / 'asset'


class MegakernelEngine:
    batch = 1

    def __init__(self, bufs: QwenBuffers, dims: QwenDims, embed, hw=None,
                 **vm_overrides):
        self.hw = hw if hasattr(hw, 'device') else load_hardware(hw or 'rtx5090')
        defaults = dict(page_bytes=PAGE_BYTES, num_pages=NUM_PAGES, consumer_warps=16,
                        instruction_slots=2, max_dynamic_semaphores=12, timing_words=TIMING_WORDS,
                        scratch_bytes=SCRATCH_BYTES,
                        smid_word=PHYSICAL_SM_WORD, timing=tm.OFF)
        defaults.update(vm_overrides)
        self.cfg = VMConfig.for_hardware(self.hw, **defaults)
        self.bufs, self.dims, self.embed = bufs, dims, embed
        self.n_sm = self.hw.device.sm_count
        self.counters = CounterLayout(dims)
        if bufs.bar.numel() != self.counters.size:
            raise ValueError('buffers and instruction counter layout differ')
        self.vm = MegakernelVM(self.cfg, self.hw, RoleOps(self.cfg, dims))
        self.globals = to_cute(bufs)
        self._graph = build_graph(dims)
        self._compiled = self._step_queues = None
        self._plan_source = 'round-robin'
        self._bindings = LaunchViews(self._view)
        self._no_timings = torch.zeros(1, 1, self.cfg.timing_words,
                                      dtype=torch.int32, device=bufs.bar.device)

    @classmethod
    def from_pretrained(cls, model_path=DEFAULT_MODEL, *, hardware='rtx5090',
                        plan=DEFAULT_ASSET / 'plan.json', max_seq=8256, compile=True, **vm_overrides):
        """Load HF once; engine.model/tokenizer remain available for HF prefill.

        Weights and KV storage are shared with the reference model, avoiding a
        second GPU weight copy. max_seq must be a multiple of 16 for KV TMA.
        """
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from megakernel_models.qwen3_5_4b.config import check_text_only
        from megakernel_models.config import resolve_checkpoint
        model_path = resolve_checkpoint(model_path)
        check_current_device(load_hardware(hardware))
        check_text_only(AutoConfig.from_pretrained(str(model_path), local_files_only=True))
        model, info = AutoModelForCausalLM.from_pretrained(
            str(model_path), dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
        if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
            raise ValueError(f'incomplete text checkpoint load: {info}')
        model.eval()
        dims = QwenDims.from_hf(model.config)
        bufs = build_buffers(model, dims, max_seq)
        engine = cls(bufs, dims, model.model.embed_tokens.weight, hw=hardware, **vm_overrides)
        engine.model = model
        engine.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        if plan is not None:
            engine.use_plan(path=plan)
        if compile:
            engine.compile()
        return engine

    @staticmethod
    def _view(tensor):
        return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic()

    @staticmethod
    def _stream():
        return cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def compile(self):
        vm, launch = self.vm, self.vm.launch_config(self.n_sm)

        @cute.jit
        def run(instructions: cute.Tensor, timings: cute.Tensor, model: QwenGlobals,
                stream: cuda.CUstream):
            vm.kernel(VMGlobals(instructions, timings), model).launch(**launch, stream=stream)

        queues = torch.zeros(self.n_sm, 1, self.cfg.instruction_words, dtype=torch.int32, device=self.bufs.bar.device)
        self._compiled = cute.compile(run, self._view(queues), self._view(self._no_timings),
                                      self.globals, self._stream())
        return self

    def step_instructions(self):
        return build_instructions(self.dims)

    def graph(self):
        return self._graph

    def use_plan(self, path=None, queues=None):
        """Load plain JSON queues or supply task-ID lists; no args restores RR."""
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
        self._step_queues = tensorize(self._graph, queues, instruction_words=self.cfg.instruction_words, device=self.bufs.bar.device)
        return self

    @property
    def plan_source(self):
        return self._plan_source

    def queues(self, queues=None):
        if isinstance(queues, torch.Tensor):
            return queues
        if queues is not None:
            if len(queues) != self.n_sm:
                raise ValueError('plan worker count differs from runtime')
            validate(self._graph, queues)
            return tensorize(self._graph, queues, instruction_words=self.cfg.instruction_words, device=self.bufs.bar.device)
        if self._step_queues is None:
            self.use_plan()
        return self._step_queues

    def prepare(self, queues=None, timings=None):
        """Prepare compilation and DLPack views outside CUDA graph capture.

        An ordinary warmup run also calls this. Only the latest queue/timing
        bindings are retained, so a long scheduling search does not retain all
        candidate queue tensors. Do not resize bound tensor storage.
        """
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
        """Complete decode of every layer + all logits; resets counters first."""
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

    def sync_state(self, cache):
        """Copy an HF hybrid cache into this engine's decode-state buffers.

        HF prefill leaves per-layer state in its own objects: keys/values for a
        full-attention layer and conv/recurrent dicts for a linear one. The
        megakernel reads its own stacked buffers, so the two must be aligned
        before a decode step. Only the prefilled prefix of the KV cache is
        copied and the next row is cleared, matching what the dense assets do.
        """
        import torch
        from megakernel_models.qwen3_5_4b.config import FULL
        dims = self.dims
        full = {layer: i for i, layer in enumerate(dims.full_layers)}
        linear = {layer: i for i, layer in enumerate(dims.linear_layers)}
        with torch.inference_mode():
            for layer, cl in enumerate(cache.layers):
                if dims.layer_types[layer] == FULL:
                    slot = full[layer]
                    keys, values = cl.keys, cl.values
                    pos = keys.shape[2]
                    if pos > self.bufs.k_cache.shape[2]:
                        raise ValueError('prefill is longer than this engine max_seq')
                    self.bufs.k_cache[slot, :, :pos].copy_(keys[0])
                    self.bufs.v_cache[slot, :, :pos].copy_(values[0])
                    if pos < self.bufs.k_cache.shape[2]:
                        self.bufs.k_cache[slot, :, pos].zero_()
                        self.bufs.v_cache[slot, :, pos].zero_()
                else:
                    slot = linear[layer]
                    self.bufs.conv_state[slot].copy_(cl.conv_states[0][0])
                    self.bufs.rec_state[slot].copy_(cl.recurrent_states[0][0])
        return self

    def step(self, token, pos):
        if not 0 <= pos < self.bufs.k_cache.shape[2]:
            raise ValueError('decode position outside the allocated KV cache')
        self.bufs.hidden.copy_(self.embed[token])
        self.bufs.pos.fill_(pos)
        if self.cfg.timing == tm.OFF:
            self.run()
        else:
            self.profile()
        return self.bufs.logits
