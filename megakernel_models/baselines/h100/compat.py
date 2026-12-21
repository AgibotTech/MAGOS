"""In-process H100 compile compatibility hooks; installed wheels stay untouched."""
from importlib.metadata import distribution
from importlib.util import spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

from agent.paths import baseline_runtime


class _BenchmarkModules:
    """Materialize temporary module overrides so Triton and Dynamo can inspect source."""

    def __init__(self, engine, version):
        self.dist = distribution(engine)
        if self.dist.version.split("+")[0] != version:
            raise RuntimeError(f"Expected {engine} {version}, found {self.dist.version}")
        self.directory = TemporaryDirectory(prefix=f"{engine}-")
        self.modules = {}

    def adapt(self, module, *edits):
        if module in sys.modules:
            raise RuntimeError(f"Apply compatibility settings before importing {module}")
        path = Path(*module.split(".")).with_suffix(".py")
        source = Path(self.dist.locate_file(path)).read_text()
        for old, new, count in edits:
            if source.count(old) != count:
                raise RuntimeError(f"Unexpected {module} source. Check the pinned environment.")
            source = source.replace(old, new)
        local = Path(self.directory.name) / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(source)
        self.modules[module] = local

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self.modules:
            return spec_from_file_location(fullname, self.modules[fullname])

    def activate(self):
        sys.meta_path.insert(0, self)
        return sorted(self.modules)


def install_sglang_compile_compat(*, pdl=True, qk_compile_guard=False):
    """Guard PDL and alternate-stream copybacks while tracing mutable GDN state."""
    baseline_runtime("sglang")
    actual = distribution("sglang").version
    if actual.split("+")[0] != "0.5.18":
        warnings.warn(f"Skipping sglang 0.5.18 compile hooks on version {actual}", RuntimeWarning, stacklevel=2)
        return []
    modules = _BenchmarkModules("sglang", "0.5.18")
    if qk_compile_guard:
        modules.adapt("sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate",
                      ("ENABLE_PDL=_ENABLE_PDL,", "ENABLE_PDL=_ENABLE_PDL and not torch.compiler.is_compiling(),", 1))
    if not pdl:
        definition = "def is_arch_support_pdl() -> bool:\n"
        modules.adapt("sglang.kernels.jit.utils.arch", (definition, definition + "    return False\n", 1))
    for kernel in ("attention.fla.layernorm_gated", "mamba.causal_conv1d_triton"):
        modules.adapt(f"sglang.kernels.ops.{kernel}",
                      ('pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() else {}',
                       'pdl_kwargs = {"USE_GDC": True, "launch_pdl": True} if is_arch_support_pdl() '
                       'and not torch.compiler.is_compiling() else {"USE_GDC": False, "launch_pdl": False}', 1))
    guards = []
    for flag, count in (("_gdn_use_alt_stream", 2), ("_qknorm_use_alt_stream", 1)):
        condition = f"            and {flag}\n"
        guards.append((condition, condition + "            and not torch.compiler.is_compiling()\n", count))
    modules.adapt("sglang.srt.models.qwen3_5", *guards)
    modules.adapt("sglang.srt.layers.attention.linear.gdn_backend",
                  ("    def forward_decode(\n", "    @torch.compiler.disable\n    def forward_decode(\n", 1))
    return modules.activate()


def install_vllm_compile_compat():
    """Ensure MRoPE positions stay contiguous at the compiled model boundary."""
    baseline_runtime("vllm")
    actual = distribution("vllm").version
    if actual.split("+")[0] != "0.32.0":
        warnings.warn(f"Skipping vllm 0.32.0 compile hooks on version {actual}", RuntimeWarning, stacklevel=2)
        return []
    modules = _BenchmarkModules("vllm", "0.32.0")
    call = "        hidden_states = self.language_model.model(\n            input_ids=input_ids,\n            positions=positions,"
    modules.adapt("vllm.model_executor.models.qwen3_5",
                  (call, "        positions = positions.contiguous()\n" + call, 1))
    return modules.activate()
