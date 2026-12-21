"""Launch the hand-written CuTe operators on the Hazy latency FIFO ABI."""

from typing import NamedTuple
from agent.paths import local_runtime

local_runtime()

import cutlass.cute as cute
from cutlass import Int32
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import from_dlpack
from Megatemplate.hardware import load_hardware
from Megatemplate.instruction import VMConfig, tensorize
from Megatemplate.runtime import MegakernelVM, VMGlobals
from agent.dag import load, load_plan
from .dag import ATTENTION
from .maps import tensor_maps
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
    pos: object


class Engine:
    def __init__(self, globs, asset, *, plan=None, timing="off"):
        hw = load_hardware("h100")
        gpu = torch.cuda.get_device_properties(globs.logits.device)
        if (
            gpu.name != hw.device.name
            or gpu.multi_processor_count != hw.device.sm_count
        ):
            raise ValueError("This latency kernel requires a 132-SM H100 SXM")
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
            num_pages=13,
            page_bytes=16384,
            scratch_bytes=4096,
            max_dynamic_semaphores=32,
            timing=timing,
        )
        graph = load(asset / "dag.json.xz")
        if any(task.words[3:] != (1, 0) for task in graph.tasks if task.opcode == ATTENTION):
            raise ValueError("The Hazy hand port requires one partition per KV head")
        vm = MegakernelVM(self.cfg, hw, LlamaOps(), physical_smid=True)
        self.queues = load_plan(plan or asset / "plan.json", graph, workers=hw.device.sm_count)
        self.instructions = tensorize(
            graph, self.queues, device=globs.logits.device, instruction_words=self.cfg.instruction_words
        )
        self.timings = torch.full(
            (*self.instructions.shape[:2], 128) if timing != "off" else (1, 1, 128),
            -1,
            dtype=torch.int32,
            device=globs.logits.device,
        )
        self.globs = globs
        self.maps = tensor_maps(globs)
        buffers = (
            self.maps,
            globs.barriers,
            globs.attn_ln_weights,
            globs.mlp_ln_weights,
            globs.lm_head_norm_weights,
            globs.rope_cos,
            globs.rope_sin,
            globs.hidden_states,
            globs.post_ln_rope_q,
            globs.attn_out,
            globs.silu_out,
        )

        def view(tensor):
            return from_dlpack(tensor, assumed_align=16)

        self.words_view, self.timings_view = view(self.instructions), view(self.timings)
        self.model_views = Globals(*(view(t.view(-1)) for t in buffers), Int32(0))
        launch = vm.launch_config(hw.device.sm_count)
        launch.update(max_number_threads=(self.cfg.threads, 1, 1), min_blocks_per_mp=1)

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
