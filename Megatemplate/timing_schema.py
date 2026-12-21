"""Timing words shared by host configuration and device instrumentation.

Rows are int32 [worker, instruction, word]. Words 0/1 store the CTA start
timer (low/high). Timestamps are nanoseconds from that start. Backends
declare additional timestamps and metadata in their own event schema.
"""
from dataclasses import dataclass


MISSING = -1
OFF, SPAN, ROLES, FINE = "off", "span", "roles", "fine"
LEVELS = (OFF, SPAN, ROLES, FINE)


def enables(level: str, needed: str) -> bool:
    return LEVELS.index(level) >= LEVELS.index(needed)


@dataclass(frozen=True)
class Field:
    """Named timing word or strided group of words."""

    name: str
    base: int
    count: int = 1
    stride: int = 1
    timestamp: bool = True
    level: str = ROLES

    def at(self, index=0):
        return self.base + index * self.stride


T_START = Field("cta_start", 0, count=2, timestamp=False, level=SPAN)
T_CTRL = Field("controller", 2, count=2)
T_LOADER = Field("dependent_loader", 4, count=2)
T_LAUNCHER = Field("nondependent_loader", 6, count=2)
T_STORER = Field("storer", 8, count=2)
T_DEP_WAIT = Field("dep_wait", 10, count=2)
T_EXIT = Field("cta_exit", 12, level=SPAN)
T_SIGNAL = Field("signal_publish", 13)  # Single outgoing release, when observed.
T_CONSUMER = Field("consumer", 16)  # begin/end at offsets 2 * warp and 2 * warp + 1


def required_words(consumer_warps: int) -> int:
    return T_CONSUMER.base + 2 * consumer_warps
