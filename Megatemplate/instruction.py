"""Host-side VM configuration, instruction encoding and worker FIFO launch views."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import gcd
from typing import TYPE_CHECKING

from . import timing_schema as tm

if TYPE_CHECKING:
    from .hardware import HardwareProfile


def _power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass(frozen=True)
class VMConfig:
    num_pages: int
    page_bytes: int
    instruction_slots: int = 2
    instruction_words: int = 32
    timing_words: int = 128    # width of the GMEM VMGlobals.timings rows (no SMEM cost)
    smid_word: int | None = None  # optional FINE metadata location, owned by the model schema
    max_dynamic_semaphores: int = 0
    page_arrivals: int | None = None  # arrivals per physical page per instruction
    scratch_bytes: int = 0  # optional private bytes per live instruction slot
    consumer_warps: int = 16
    auxiliary_warps: int = 4   # dependent_loader, storer, nondependent_loader, controller
    timing: str = tm.OFF
    remap_pages: bool = True
    prefetch_role: str = "nondependent_loader"

    def __post_init__(self):
        if self.prefetch_role not in ("dependent_loader", "nondependent_loader", "storer", "consumer", "worker"):
            raise ValueError("unknown prefetch role")
        if self.instruction_slots < 2 or not _power_of_two(self.instruction_slots):
            raise ValueError("instruction_slots must be a power of two >= 2")
        if self.num_pages < 1 or self.page_bytes < 1:
            raise ValueError("page count and size must be positive")
        if self.instruction_words < 1 or self.timing_words < 1:
            raise ValueError("instruction_words and timing_words must be positive")
        if self.max_dynamic_semaphores < 0 or self.scratch_bytes < 0:
            raise ValueError("slot storage sizes must be nonnegative")
        if self.timing not in tm.LEVELS:
            raise ValueError(f"timing must be one of {tm.LEVELS}, got {self.timing!r}")
        if self.page_arrivals is None:
            object.__setattr__(self, "page_arrivals", self.consumer_warps)
        largest_count = self.page_arrivals * (1 << (self.page_barrier_levels - 1))
        if not 1 <= largest_count < 1 << 20:
            raise ValueError("page arrival target exceeds the mbarrier count range")
        if self.records(tm.SPAN) and self.timing_words <= tm.T_EXIT.base:
            raise ValueError("timing row is too short for VM span fields")
        if self.records(tm.ROLES) and self.timing_words < tm.required_words(self.consumer_warps):
            raise ValueError(f"timing={self.timing!r} needs timing_words >= "
                             f"{tm.required_words(self.consumer_warps)}")
        if self.smid_word is not None:
            if type(self.smid_word) is not int or not 0 <= self.smid_word < self.timing_words:
                raise ValueError("smid_word must name a word inside the timing row")
            if (self.smid_word <= tm.T_SIGNAL.base or
                    tm.T_CONSUMER.base <= self.smid_word < tm.required_words(self.consumer_warps)):
                raise ValueError("smid_word overlaps a VM timing field")
        if self.consumer_warps < 1 or self.auxiliary_warps < 1:
            raise ValueError("at least one worker warp and the controller are required")

    def records(self, level: str) -> bool:
        """True if this config records at least everything `level` does."""
        return tm.enables(self.timing, level)

    @property
    def page_barrier_levels(self) -> int:
        return self.instruction_slots.bit_length() - 1

    @property
    def total_warps(self) -> int:
        return self.consumer_warps + self.auxiliary_warps

    @property
    def threads(self) -> int:
        return self.total_warps * 32

    @property
    def page_alignment(self) -> int:
        return gcd(self.page_bytes, 128)  # preserve the page pointer ABI on aligned layouts

    @property
    def slot_bytes(self) -> int:
        off = 4 * (self.instruction_words + (self.num_pages if self.remap_pages else 0))
        if self.max_dynamic_semaphores:
            off = _align(off, 8) + self.max_dynamic_semaphores * 8
        if self.scratch_bytes:
            return _align(_align(off, 128) + self.scratch_bytes, 128)
        return off

    @property
    def smem_bytes(self) -> int:
        """Launch allocation, including the CuTe allocator's base alignment slack."""
        off = _align(self.instruction_slots * self.slot_bytes, 8)
        off += self.instruction_slots * (16 + (4 if self.max_dynamic_semaphores else 0))
        off = _align(off, 8) + self.num_pages * self.page_barrier_levels * 8
        if self.records(tm.SPAN):
            off += 8
        return _align(_align(off, 1024) + self.num_pages * self.page_bytes, 1024) + 1024

    @classmethod
    def for_hardware(cls, hw: "HardwareProfile", **overrides) -> "VMConfig":
        """Honor an explicit pool or fit the largest one including page metadata."""
        scratch = overrides.get("scratch_bytes", 0)
        if isinstance(scratch, Mapping):
            if any(type(n) is not int or n < 0 for n in scratch.values()):
                raise ValueError("per-opcode scratch sizes must be nonnegative byte counts")
            overrides["scratch_bytes"] = max(scratch.values(), default=0)
        cfg = cls(**{"num_pages": 1, **overrides})
        if "num_pages" not in overrides:
            limit = hw.device.smem_per_block_optin_bytes
            lo, hi = 1, limit // cfg.page_bytes
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if replace(cfg, num_pages=mid).smem_bytes <= limit:
                    lo = mid
                else:
                    hi = mid - 1
            cfg = replace(cfg, num_pages=lo)
        cfg.check_hardware(hw)
        return cfg

    def check_hardware(self, hw: "HardwareProfile") -> None:
        d = hw.device
        if self.threads > d.max_threads_per_block:
            raise ValueError(f"{self.threads} threads > {d.max_threads_per_block} on {hw.name}")
        if self.smem_bytes > d.smem_per_block_optin_bytes:
            raise ValueError(
                f"VM needs {self.smem_bytes}B SMEM ({self.num_pages} x {self.page_bytes}B pages) "
                f"> {d.smem_per_block_optin_bytes}B on {hw.name}"
            )
        if not hw.features.mbarrier:
            raise ValueError(f"{hw.name} lacks mbarrier support required by the VM")


@dataclass(frozen=True)
class Instruction:
    """Opcode-specific encoding is provided by the model/operator module.

    [opcode, *payload, zero_padding]; index 1 has no universal interpretation.
    """
    opcode: int
    payload: tuple[int, ...] = ()

    def encode(self, width: int = 32) -> list[int]:
        words = [int(self.opcode), *(int(x) for x in self.payload)]
        if len(words) > width:
            raise ValueError(f"instruction uses {len(words)} > {width} words")
        if any(not -(1 << 31) <= x < (1 << 31) for x in words):
            raise ValueError("instruction fields must fit int32")
        return words + [0] * (width - len(words))


MAX_WAITS = 3
W_NWAIT = 1
W_WAITS = 2
W_SIG_BASE = W_WAITS + 3 * MAX_WAITS
W_SIG_DIV = W_SIG_BASE + 1
HEADER_WORDS = W_SIG_DIV + 1


@dataclass(frozen=True)
class Wait:
    """Wait until bar[first + i] >= target for every i < count."""
    first: int
    target: int
    count: int = 1


@dataclass(frozen=True)
class Signal:
    """Tile t done -> bar[base + t // div] += 1."""
    base: int
    div: int = 1


def header(waits=(), signal: Signal | None = None, *, wait_slots=MAX_WAITS) -> tuple[int, ...]:
    """Host side: header words 1 .. HEADER_WORDS-1, to prepend to an op's payload."""
    waits = tuple(waits)
    if len(waits) > wait_slots:
        raise ValueError(f"{len(waits)} wait entries > wait_slots={wait_slots}")
    words = [len(waits)]
    for w in waits:
        if not (w.count > 0 and w.first >= 0 and w.target > 0):
            raise ValueError(f"bad wait entry {w}")
        words += [w.first, w.count, w.target]
    words += [0, 0, 0] * (wait_slots - len(waits))
    words += [signal.base, signal.div] if signal else [-1, 1]
    return tuple(words)


def parse_header(words, *, wait_slots=MAX_WAITS) -> tuple[list[Wait], Signal | None]:
    """Inverse of header() for an encoded instruction (word 0 = opcode)."""
    if not 0 <= words[W_NWAIT] <= wait_slots:
        raise ValueError("wait list exceeds instruction header")
    waits = [Wait(first=words[W_WAITS + 3 * i], count=words[W_WAITS + 3 * i + 1],
                  target=words[W_WAITS + 3 * i + 2]) for i in range(words[W_NWAIT])]
    pos = W_WAITS + 3 * wait_slots
    base = words[pos]
    return waits, (Signal(base, words[pos + 1]) if base >= 0 else None)


def tensorize(g, queues, device="cpu", *, instruction_words=None):
    """Pack worker FIFOs into an int32 tensor, padding shorter queues with NOPs."""
    import torch

    records = [t.words for t in g.tasks]
    longest = max(map(len, records), default=0)
    words = longest if instruction_words is None else instruction_words
    if words < 1 or words < longest:
        raise ValueError("instruction_words must fit every encoded task")
    if any(len(row) != words for row in records):
        records = [tuple(row) + (0,) * (words - len(row)) for row in records]
    out = torch.zeros((len(queues), max(map(len, queues)), words), dtype=torch.int32, device=device)
    for w, q in enumerate(queues):
        if q:
            out[w, :len(q)] = torch.tensor([records[i] for i in q], dtype=torch.int32, device=device)
    return out


class LaunchViews:
    """Cache the current queue and timing arguments across launches and capture."""

    def __init__(self, convert):
        self.convert = convert
        self.tensors = self.views = (None, None)

    def prepare(self, queues, timings, *, capturing=False):
        old_queues, old_timings = self.tensors
        if queues is old_queues and timings is old_timings:
            return
        if capturing:
            raise RuntimeError("prepare queue/timing views before CUDA graph capture")
        self.views = (self.views[0] if queues is old_queues else self.convert(queues),
                      self.views[1] if timings is old_timings else self.convert(timings))
        self.tensors = (queues, timings)
