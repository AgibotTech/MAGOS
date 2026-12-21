"""Hardware profiles for Megatemplate device limits and architecture features."""
from __future__ import annotations

import ctypes
import json
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import yaml

HARDWARE_DIR = Path(__file__).resolve().parent / "arch"


@dataclass(frozen=True)
class DeviceLimits:
    name: str
    vendor: str
    compute_capability: tuple[int, int]
    arch: str                          # CuTe DSL target, e.g. "sm_120a"
    sm_count: int
    warp_size: int
    max_threads_per_block: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    registers_per_sm: int
    registers_per_block: int
    max_registers_per_thread: int
    smem_per_sm_bytes: int
    smem_per_block_optin_bytes: int    # usable dynamic SMEM per CTA after opt-in
    smem_reserved_per_block_bytes: int
    l2_cache_bytes: int
    gmem_bytes: int
    gmem_bandwidth_gbps: float
    sm_clock_mhz: int


@dataclass(frozen=True)
class Features:
    mbarrier: bool
    tma: bool
    cluster_launch: bool
    setmaxnreg: bool                   # warpgroup register reallocation
    wgmma: bool
    tcgen05: bool
    tmem: bool                         # architecture supports tensor memory
    mma_sync_dtypes: tuple[str, ...] = ()


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    device: DeviceLimits
    features: Features

    @classmethod
    def from_dict(cls, d: dict) -> "HardwareProfile":
        dev = dict(d["device"])
        dev["compute_capability"] = tuple(dev["compute_capability"])
        feat = dict(d["features"])
        feat["mma_sync_dtypes"] = tuple(feat.get("mma_sync_dtypes", ()))
        return cls(
            name=d["name"],
            device=DeviceLimits(**dev),
            features=Features(**feat),
        )


def load_hardware(name_or_path: str | os.PathLike | None = None) -> HardwareProfile:
    """Load by profile name, file path, or $MK_HARDWARE."""
    ref = name_or_path or os.environ.get("MK_HARDWARE")
    if ref is None:
        raise ValueError("no hardware profile given and MK_HARDWARE is unset")
    path = Path(ref)
    if not path.suffix:
        candidates = [HARDWARE_DIR / f"{ref}{ext}" for ext in (".yaml", ".yml", ".json")]
        path = next((p for p in candidates if p.exists()), candidates[0])
    text = path.read_text()
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    return HardwareProfile.from_dict(data)


def check_current_device(
    hw: HardwareProfile,
    ordinal: int = 0,
    *,
    exact_sm_count: bool = False,
) -> dict:
    """Verify the active CUDA device satisfies the hardware profile."""
    dev = _query_cuda_device(ordinal)
    if dev["compute_capability"] != hw.device.compute_capability:
        raise RuntimeError(
            f"hardware profile {hw.name!r}: compute_capability={hw.device.compute_capability} "
            f"but device {ordinal} ({dev['name']}) has {dev['compute_capability']}"
        )
    if dev["smem_per_block_optin_bytes"] < hw.device.smem_per_block_optin_bytes:
        raise RuntimeError(
            f"hardware profile {hw.name!r}: smem_per_block_optin_bytes={hw.device.smem_per_block_optin_bytes} "
            f"but device {ordinal} ({dev['name']}) has {dev['smem_per_block_optin_bytes']}"
        )
    if exact_sm_count:
        if dev["sm_count"] != hw.device.sm_count:
            raise RuntimeError(
                f"hardware profile {hw.name!r}: sm_count={hw.device.sm_count} "
                f"but device {ordinal} ({dev['name']}) has {dev['sm_count']}"
            )
    elif dev["sm_count"] < hw.device.sm_count:
        raise RuntimeError(
            f"hardware profile {hw.name!r}: requires at least {hw.device.sm_count} SMs "
            f"but device {ordinal} ({dev['name']}) has {dev['sm_count']}"
        )
    elif dev["sm_count"] > hw.device.sm_count:
        warnings.warn(
            f"hardware profile {hw.name!r} targets {hw.device.sm_count} SMs; "
            f"device {ordinal} ({dev['name']}) has {dev['sm_count']} SMs and will run with {hw.device.sm_count} workers",
            RuntimeWarning,
            stacklevel=2,
        )
    return dev


# --------------------------------------------------------------------------- #
# Detection through the CUDA driver API (no torch / cuda-python dependency).
# --------------------------------------------------------------------------- #
_CU_ATTR = {
    "max_threads_per_block": 1,
    "warp_size": 10,
    "registers_per_block": 12,
    "clock_khz": 13,
    "sm_count": 16,
    "mem_clock_khz": 36,
    "bus_width_bits": 37,
    "l2_cache_bytes": 38,
    "max_threads_per_sm": 39,
    "cc_major": 75,
    "cc_minor": 76,
    "smem_per_sm_bytes": 81,
    "registers_per_sm": 82,
    "smem_per_block_optin_bytes": 97,
    "max_blocks_per_sm": 106,
    "smem_reserved_per_block_bytes": 111,
    "cluster_launch": 120,
}


def _query_cuda_device(ordinal: int = 0) -> dict:
    cu = ctypes.CDLL("libcuda.so.1")
    if cu.cuInit(0) != 0:
        raise RuntimeError("cuInit failed")
    dev = ctypes.c_int()
    if cu.cuDeviceGet(ctypes.byref(dev), ordinal) != 0:
        raise RuntimeError(f"no CUDA device {ordinal}")

    raw = {}
    for key, attr in _CU_ATTR.items():
        v = ctypes.c_int()
        if cu.cuDeviceGetAttribute(ctypes.byref(v), attr, dev) != 0:
            raise RuntimeError(f"cuDeviceGetAttribute({key}) failed")
        raw[key] = v.value
    name = ctypes.create_string_buffer(256)
    cu.cuDeviceGetName(name, 256, dev)
    mem = ctypes.c_size_t()
    cu.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)

    major, minor = raw["cc_major"], raw["cc_minor"]
    # DDR: two transfers per memory clock.
    bandwidth = raw["mem_clock_khz"] * 1e3 * 2 * raw["bus_width_bits"] / 8 / 1e9
    return {
        "name": name.value.decode(),
        "vendor": "nvidia",
        "compute_capability": (major, minor),
        # Arch-specific ("a") target unlocks mbarrier/TMA/etc. PTX in CuTe DSL.
        "arch": f"sm_{major}{minor}a" if major >= 9 else f"sm_{major}{minor}",
        "sm_count": raw["sm_count"],
        "warp_size": raw["warp_size"],
        "max_threads_per_block": raw["max_threads_per_block"],
        "max_threads_per_sm": raw["max_threads_per_sm"],
        "max_blocks_per_sm": raw["max_blocks_per_sm"],
        "registers_per_sm": raw["registers_per_sm"],
        "registers_per_block": raw["registers_per_block"],
        "max_registers_per_thread": 255,
        "smem_per_sm_bytes": raw["smem_per_sm_bytes"],
        "smem_per_block_optin_bytes": raw["smem_per_block_optin_bytes"],
        "smem_reserved_per_block_bytes": raw["smem_reserved_per_block_bytes"],
        "l2_cache_bytes": raw["l2_cache_bytes"],
        "gmem_bytes": mem.value,
        "gmem_bandwidth_gbps": round(bandwidth, 1),
        "sm_clock_mhz": raw["clock_khz"] // 1000,
        "_cluster_launch": bool(raw["cluster_launch"]),
    }


def _detect_yaml(ordinal: int = 0) -> str:
    dev = _query_cuda_device(ordinal)
    cluster = dev.pop("_cluster_launch")
    dev["compute_capability"] = list(dev["compute_capability"])
    doc = {
        "name": "CHANGE_ME",
        "device": dev,
        "features": {
            "mbarrier": "TODO",
            "tma": "TODO",
            "cluster_launch": cluster,
            "setmaxnreg": "TODO",
            "wgmma": "TODO",
            "tcgen05": "TODO",
            "tmem": "TODO",
            "mma_sync_dtypes": "TODO",
        },
    }
    header = (
        "# Generated by `python -m Megatemplate.hardware detect`.\n"
        "# `device` is measured; fill every TODO in `features` from the arch docs.\n"
    )
    return header + yaml.safe_dump(doc, sort_keys=False)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "detect":
        print(_detect_yaml(int(sys.argv[2]) if len(sys.argv) > 2 else 0), end="")
    elif len(sys.argv) >= 3 and sys.argv[1] == "check":
        check_current_device(load_hardware(sys.argv[2]))
        print(f"{sys.argv[2]}: matches current device")
    else:
        print("usage: python -m Megatemplate.hardware detect [ordinal] | check <profile>")
        sys.exit(2)
