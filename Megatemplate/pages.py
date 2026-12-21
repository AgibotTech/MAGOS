"""Read-only instruction context passed to CuTe opcode callbacks."""
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int8, Int32, Int64

from . import arch, timing as tm
from .hardware import HardwareProfile
from .instruction import VMConfig


def make_storage_types(cfg: VMConfig):
    """Generate compile-time CuTe structs for a selected backend configuration."""
    @cute.struct
    class InstructionState:
        instruction: cute.struct.MemRange[Int32, cfg.instruction_words]
        if cfg.remap_pages:
            pid_order: cute.struct.MemRange[Int32, cfg.num_pages]
        if cfg.max_dynamic_semaphores:
            semaphores: cute.struct.MemRange[Int64, cfg.max_dynamic_semaphores]
        if cfg.scratch_bytes:
            scratch: cute.struct.Align[cute.struct.MemRange[Int8, cfg.scratch_bytes], 128]

    slot_stride = InstructionState.__sizeof__()

    @cute.struct
    class SharedStorage:
        slots: cute.struct.Align[
            cute.struct.MemRange[Int8, cfg.instruction_slots * slot_stride], 128
        ]

        instruction_arrived: cute.struct.MemRange[Int64, cfg.instruction_slots]
        instruction_finished: cute.struct.MemRange[Int64, cfg.instruction_slots]
        if cfg.max_dynamic_semaphores:
            semaphore_counts: cute.struct.MemRange[Int32, cfg.instruction_slots]

        page_finished: cute.struct.MemRange[
            Int64, cfg.num_pages * cfg.page_barrier_levels
        ]

        if cfg.records("span"):
            start_time: cute.struct.MemRange[Int64, 1]

        # One CTA-wide physical page pool, shared by all instruction slots.
        pages: cute.struct.Align[
            cute.struct.MemRange[Int8, cfg.num_pages * cfg.page_bytes], 1024
        ]

    return InstructionState, SharedStorage


def _smem_ptr(raw, dtype, alignment):
    return cute.make_ptr(dtype, raw.toint(), cute.AddressSpace.smem, assumed_align=alignment)


@cute.jit
def page_barrier_ptr(cfg: VMConfig, shared, pid, level):
    """mbarrier guarding physical page `pid` at pipeline-stage bit `level`."""
    return shared.page_finished.data_ptr() + pid * cfg.page_barrier_levels + level


@dataclass(frozen=True)
class OpContext:
    cfg: VMConfig
    hw: HardwareProfile
    shared: object  # SharedStorage view (CTA-wide)
    slot: object    # InstructionState view of this instruction's ring slot
    q: object       # Int32: instruction index within this CTA's queue
    lane: object    # Int32
    warp: object    # Int32 hardware warp index; consumers are warps 0..consumer_warps-1
    timings: object  # VMGlobals.timings (GMEM); written per cfg.timing level
    worker: object   # Int32 queue index of this CTA
    instructions: object  # GMEM queue tensor for optional lookahead

    @property
    def opcode(self):
        return self.slot.instruction[0]

    @cute.jit
    def inst(self, i):
        """Instruction word i (word 0 is the opcode)."""
        return (self.slot.instruction.data_ptr() + i).load()

    @cute.jit
    def pid(self, lid):
        """Physical page id currently backing logical page `lid`."""
        if cutlass.const_expr(self.cfg.remap_pages):
            return (self.slot.pid_order.data_ptr() + lid).load()
        else:
            return lid

    @cute.jit
    def page_ptr(self, lid, dtype=Int8):
        """Start of the logical page, with alignment guaranteed by the physical stride."""
        return _smem_ptr(self.shared.pages.data_ptr() + self.pid(lid) * self.cfg.page_bytes, dtype, self.cfg.page_alignment)

    @cute.jit
    def page_tensor(self, lid, dtype, layout):
        """Typed SMEM tensor view over logical page `lid`."""
        return cute.make_tensor(self.page_ptr(lid, dtype), layout)

    @cute.jit
    def wait_page(self, lid):
        """Block until every earlier instruction has released this page."""
        pid = self.pid(lid)
        for level in cutlass.range_constexpr(self.cfg.page_barrier_levels):
            arch.wait(self.hw,
                page_barrier_ptr(self.cfg, self.shared, pid, level), (self.q >> level) & 1
            )

    @cute.jit
    def finish_page(self, lid, count):
        """The CALLING THREAD arrives `count` times on the page release barrier.

        A page is released once it received cfg.page_arrivals arrivals in total
        for this instruction, e.g. one per consumer warp (warp_finish_page(lid, 1))
        or all at once by the dependent_loader for an unused page.
        """
        pid = self.pid(lid)
        for level in cutlass.range_constexpr(self.cfg.page_barrier_levels):
            arch.arrive(self.hw,
                page_barrier_ptr(self.cfg, self.shared, pid, level), arrive_count=count
            )

    @cute.jit
    def warp_finish_page(self, lid, count):
        """Lane 0 arrives `count` times on behalf of the whole warp."""
        if self.lane == 0:
            self.finish_page(lid, count)

    @cute.jit
    def release_pages(self, begin, end):
        """WHOLE WARP: wait for and return every logical page in [begin, end)."""
        for base in range((self.cfg.num_pages + 31) // 32):
            lid = begin + base * 32 + self.lane
            if lid < end:
                self.wait_page(lid)
                self.finish_page(lid, self.cfg.page_arrivals)

    @cute.jit
    def record(self, field, index=0):
        """ONE thread: stamp a timing field of this instruction (timing.Field, or
        a raw word index). Compiled out unless cfg.timing reaches its level."""
        level = cutlass.const_expr(getattr(field, "level", tm.ROLES))
        if cutlass.const_expr(self.cfg.records(level)):
            word = field.at(index) if cutlass.const_expr(hasattr(field, "at")) else field
            tm.record(self.timings, self.shared, self.worker, self.q, word)

    @cute.jit
    def record_value(self, field, value, index=0):
        """ONE thread: store a metadata word (a value, not a time)."""
        level = cutlass.const_expr(getattr(field, "level", tm.FINE))
        if cutlass.const_expr(self.cfg.records(level)):
            word = field.at(index) if cutlass.const_expr(hasattr(field, "at")) else field
            tm.record_value(self.timings, self.worker, self.q, word, value)

    @cute.jit
    def sem(self, i):
        """Pointer to this slot's dynamic mbarrier i (init it in init_semaphores)."""
        return self.slot.semaphores.data_ptr() + i

    @cute.jit
    def scratch_ptr(self, dtype=Int8):
        """128B-aligned pointer to this slot's scratch (cfg.scratch_bytes)."""
        return _smem_ptr(self.slot.scratch.data_ptr(), dtype, 128)
