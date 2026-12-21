"""Scratch and cache directories; call before importing GPU libraries."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build_root() -> Path:
    value = os.environ.get("MAGOS_BUILD_DIR")
    if not value:
        return ROOT / "build"
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


BUILD = build_root()


def _directories(root: Path, **paths: str) -> None:
    for name, relative in paths.items():
        if name in os.environ:
            continue
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)


def local_runtime(scratch: Path | None = None) -> Path:
    target = build_root() if scratch is None else Path(scratch).expanduser()
    _directories(
        target,
        TMPDIR="runtime",
        CUDA_CACHE_PATH="cache/cuda",
        CUTE_DSL_CACHE_DIR="cache/cute",
        CUTE_DSL_DUMP_DIR="cute",
        TORCH_HOME="cache/torch",
        MPLCONFIGDIR="cache/matplotlib",
        PIP_CACHE_DIR="cache/pip",
        TORCHINDUCTOR_CACHE_DIR="cache/inductor",
        TRITON_CACHE_DIR="cache/triton",
    )
    if os.environ.get("MAGOS_LOCAL_HF_CACHE") == "1":
        for name in ("hub", "xet", "assets", "modules"):
            os.environ.setdefault(f"HF_{name.upper()}_CACHE", str(target / "cache/huggingface" / name))
    if "TMPDIR" in os.environ:
        tempfile.tempdir = os.environ["TMPDIR"]
    os.environ.setdefault("USE_TF", "0")
    return ROOT


def baseline_runtime(engine: str = "") -> None:
    scratch = build_root() / "baselines" / engine
    local_runtime(scratch)
    _directories(
        scratch,
        SGLANG_CACHE_DIR="cache/sglang",
        SGLANG_JIT_CACHE_DIR="cache/sglang_jit",
        XDG_CONFIG_HOME="config",
        TORCH_EXTENSIONS_DIR="cache/torch_extensions",
        VLLM_CACHE_ROOT="cache/vllm",
        FLASHINFER_WORKSPACE_BASE="cache/flashinfer",
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def resolve(path: str | os.PathLike) -> Path:
    value = Path(path).expanduser()
    return value if value.is_absolute() else ROOT / value
