"""Isolate test scratch paths from the repository build/ directory."""
from __future__ import annotations

import tempfile
import pytest

_RUNTIME_VARS = (
    "TMPDIR", "CUDA_CACHE_PATH", "CUTE_DSL_CACHE_DIR", "CUTE_DSL_DUMP_DIR", "TORCH_HOME",
    "MPLCONFIGDIR", "PIP_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
    "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE", "HF_MODULES_CACHE", "MAGOS_LOCAL_HF_CACHE",
)


@pytest.fixture(autouse=True)
def _isolate_runtime_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGOS_BUILD_DIR", str(tmp_path / "build"))
    for var in _RUNTIME_VARS:
        monkeypatch.delenv(var, raising=False)
    prev = tempfile.tempdir
    yield
    tempfile.tempdir = prev
