"""CuTe device timing writes; host schemas live in timing_schema."""
import cutlass.cute as cute
from cutlass import Int32
from .timing_schema import *

@cute.jit
def record(timings: cute.Tensor, shared, worker, q, event):
    """ONE thread: timings[worker, q, event] = ns since this CTA started."""
    t0 = shared.start_time.data_ptr().load()
    timings[(worker, q, event)] = Int32(cute.arch.globaltimer() - t0)


@cute.jit
def record_value(timings: cute.Tensor, worker, q, event, value):
    """ONE thread: store a metadata word (not a time)."""
    timings[(worker, q, event)] = Int32(value)


@cute.jit
def record_start(timings: cute.Tensor, shared, worker, q):
    """ONE thread: store this CTA's start time (absolute ns) in row (worker, q)."""
    t0 = shared.start_time.data_ptr().load()
    timings[(worker, q, T_START.at(0))] = Int32(t0 & 0xFFFFFFFF)
    timings[(worker, q, T_START.at(1))] = Int32(t0 >> 32)
