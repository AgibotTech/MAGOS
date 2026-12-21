"""Persistent worker queues, instruction slots and phased shared-page handoff.

The backend supplies opcode handlers and the global release/acquire protocol.
See skills/build-megakernel for the default roles and optional callbacks.
"""
from dataclasses import dataclass, field
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import dsl_user_op
try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

from . import arch, timing as tm
from .hardware import HardwareProfile
from .pages import OpContext, make_storage_types, page_barrier_ptr
from .instruction import VMConfig


class VMGlobals(NamedTuple):
    instructions: cute.Tensor   # int32 [num_workers, padded_queue_length, instruction_words]
    timings: cute.Tensor        # int32 [num_workers, padded_queue_length, timing_words] (timing.py)


@dsl_user_op
def _mbarrier_inval(ptr: cute.Pointer, *, loc=None, ip=None):
    """Invalidate a slot only after all worker warps have finished using it."""
    cute.arch.inline_ptx(
        "mbarrier.inval.shared::cta.b64 [{$r0}];", read_only_args=[ptr.toint()], loc=loc, ip=ip
    )


@dataclass(frozen=True, eq=False)
class MegakernelVM:
    """Specialize the persistent kernel for one backend and shared-memory layout."""

    cfg: VMConfig
    hw: HardwareProfile
    ops: object
    physical_smid: bool = False
    InstructionState: type = field(init=False)
    SharedStorage: type = field(init=False)

    def __post_init__(self):
        self.cfg.check_hardware(self.hw)
        if not hasattr(self.ops, "worker") and self.cfg.auxiliary_warps != 4:
            raise ValueError("provide ops.worker(ctx, model) for a custom warp layout")
        if not self.cfg.remap_pages and any(hasattr(self.ops, name) for name in
                                            ("release_lid", "acquire_rank", "fixed_page_id")):
            raise ValueError("page mapping callbacks require remap_pages=True")
        istate, shared = make_storage_types(self.cfg)
        object.__setattr__(self, "InstructionState", istate)
        object.__setattr__(self, "SharedStorage", shared)
        # Host estimate (used to size the page pool) must match the real layout.
        if self.SharedStorage.__sizeof__() + 1024 != self.cfg.smem_bytes:
            raise AssertionError(
                f"VMConfig.smem_bytes={self.cfg.smem_bytes} out of sync with SharedStorage "
                f"({self.SharedStorage.__sizeof__()} + 1024 alignment slack)"
            )

    def launch_config(self, num_workers: int | None = None) -> dict:
        """kwargs for kernel(...).launch(): one persistent CTA per worker queue."""
        workers = self.hw.device.sm_count if num_workers is None else num_workers
        if not 1 <= workers <= self.hw.device.sm_count:
            raise ValueError(f"workers must be in [1, {self.hw.device.sm_count}] for co-residency")
        return dict(grid=(workers, 1, 1), block=(self.cfg.threads, 1, 1), smem=self.cfg.smem_bytes)

    @cute.jit
    def _slot(self, shared, ring):
        offset = ring * self.InstructionState.__sizeof__()
        return self.InstructionState(shared.slots.data_ptr() + offset)

    @cute.jit
    def _ctx(self, vm, shared, slot, worker, q, lane, warp):
        return OpContext(self.cfg, self.hw, shared, slot, q, lane, warp, vm.timings, worker, vm.instructions)

    @cute.jit
    def _record(self, vm, shared, worker, q, field, index=0):
        """ONE thread; compiled out unless cfg.timing reaches the field's level."""
        if cutlass.const_expr(self.cfg.records(field.level)):
            tm.record(vm.timings, shared, worker, q, field.at(index))
            if cutlass.const_expr(field.name == "controller" and self.cfg.records(tm.FINE)
                                  and self.cfg.smid_word is not None):
                tm.record_value(vm.timings, worker, q, self.cfg.smid_word, cute.arch.smid())

    @cute.jit
    def _initialize_shared(self, shared, tid):
        # One thread per independent slot semaphore; controller is NOT counted.
        for i in range(tid, self.cfg.instruction_slots, self.cfg.threads):
            cute.arch.mbarrier_init(shared.instruction_arrived.data_ptr() + i, 1)
            cute.arch.mbarrier_init(
                shared.instruction_finished.data_ptr() + i,
                self.cfg.total_warps - 1,
            )

        # Complete the initial phase so the first instruction can acquire every page.
        for pid in range(tid, self.cfg.num_pages, self.cfg.threads):
            for level in cutlass.range_constexpr(self.cfg.page_barrier_levels):
                ptr = page_barrier_ptr(self.cfg, shared, pid, level)
                count = self.cfg.page_arrivals * (1 << level)
                cute.arch.mbarrier_init(ptr, count)
                arch.arrive(self.hw, ptr, arrive_count=count)

        if tid == 0:
            if cutlass.const_expr(self.cfg.records(tm.SPAN)):
                shared.start_time.data_ptr().store(cute.arch.globaltimer())

        # All threads must see initialized barriers before entering role loops.
        arch.init_fence(self.hw)
        arch.shared_fence(self.hw)
        cute.arch.sync_threads()

    @cute.jit
    def _invalidate_slot(self, shared, ring, lane):
        # Called only once old instruction q - SLOTS is fully finished.
        if cutlass.const_expr(self.cfg.max_dynamic_semaphores > 0):
            slot = self._slot(shared, ring)
            count = (shared.semaphore_counts.data_ptr() + ring).load()
            for i in range(lane, count, 32):
                _mbarrier_inval(slot.semaphores.data_ptr() + i)
            cute.arch.sync_warp()

    @cute.jit
    def controller_loop(self, vm: VMGlobals, model, shared, worker_id, warp, lane, n):
        for q in range(n):
            ring = q % self.cfg.instruction_slots
            slot = self._slot(shared, ring)

            # All worker warps must retire the previous generation before reuse.
            if q >= self.cfg.instruction_slots:
                old_phase = ((q - self.cfg.instruction_slots) // self.cfg.instruction_slots) & 1
                arch.wait(self.hw,
                    shared.instruction_finished.data_ptr() + ring, old_phase
                )
                self._invalidate_slot(shared, ring, lane)
            if lane == 0:
                self._record(vm, shared, worker_id, q, tm.T_CTRL)
                # SPAN keeps only the first row per CTA: a launch still has a
                # first-in / last-out span without a stamp on every instruction.
                if cutlass.const_expr(self.cfg.records(tm.ROLES)):
                    tm.record_start(vm.timings, shared, worker_id, q)
                elif cutlass.const_expr(self.cfg.records(tm.SPAN)):
                    if q == 0:
                        tm.record_start(vm.timings, shared, worker_id, q)

            # Cooperatively fetch arbitrary-width instruction records.
            width = self.cfg.instruction_words
            if cutlass.const_expr(hasattr(self.ops, "fetch_width")):
                width = self.ops.fetch_width(vm.instructions, width)
            for i in range(lane, width, 32):
                (slot.instruction.data_ptr() + i).store(vm.instructions[worker_id, q, i])
            cute.arch.sync_warp()

            ctx = self._ctx(vm, shared, slot, worker_id, q, lane, warp)
            if cutlass.const_expr(hasattr(self.ops, "prepare_slot")):
                self.ops.prepare_slot(ctx, model)
                cute.arch.sync_warp()
            if cutlass.const_expr(self.cfg.remap_pages):
                # Match incoming requests to the predecessor's release order.
                for lid in range(lane, self.cfg.num_pages, 32):
                    pid = Int32(lid)
                    fixed = Int32(-1)
                    if cutlass.const_expr(hasattr(self.ops, "fixed_page_id")):
                        fixed = Int32(self.ops.fixed_page_id(ctx, model, lid))
                    if fixed >= 0:
                        pid = fixed
                    elif q != 0:
                        previous_ring = (ring + self.cfg.instruction_slots - 1) % self.cfg.instruction_slots
                        prev_slot = self._slot(shared, previous_ring)
                        prev_opcode = prev_slot.instruction[0]
                        rank = Int32(lid)
                        if cutlass.const_expr(hasattr(self.ops, "acquire_rank")):
                            if slot.instruction[0] != 0:
                                rank = Int32(self.ops.acquire_rank(ctx, model, lid))
                        old_lid = rank  # NOP => identity release order
                        if cutlass.const_expr(hasattr(self.ops, "release_lid")):
                            if prev_opcode != 0:
                                prev_ctx = self._ctx(vm, shared, prev_slot, worker_id, q - 1, lane, warp)
                                old_lid = Int32(self.ops.release_lid(prev_ctx, model, rank))
                        pid = (prev_slot.pid_order.data_ptr() + old_lid).load()
                    (slot.pid_order.data_ptr() + lid).store(pid)
                cute.arch.sync_warp()

            # Each initializer orders its own writes before lane 0 publishes the slot.
            count = Int32(0)
            if cutlass.const_expr(self.cfg.max_dynamic_semaphores > 0):
                if slot.instruction[0] != 0:
                    if cutlass.const_expr(hasattr(self.ops, "init_semaphores_parallel")):
                        count = Int32(self.ops.init_semaphores_parallel(ctx, model))
                    elif cutlass.const_expr(hasattr(self.ops, "init_semaphores")):
                        if lane == 0:
                            count = Int32(self.ops.init_semaphores(ctx, model))
                arch.init_fence(self.hw)
                cute.arch.sync_warp()
            if lane == 0:
                if cutlass.const_expr(self.cfg.max_dynamic_semaphores > 0):
                    (shared.semaphore_counts.data_ptr() + ring).store(count)
                arch.shared_fence(self.hw)
                self._record(vm, shared, worker_id, q, tm.T_CTRL, 1)
                arch.arrive(self.hw, shared.instruction_arrived.data_ptr() + ring)

        # Drain final slots and invalidate their live opcode barriers.
        for j in range(self.cfg.instruction_slots):
            q_last = n - self.cfg.instruction_slots + j
            if q_last >= 0:
                ring = q_last % self.cfg.instruction_slots
                arch.wait(self.hw,
                    shared.instruction_finished.data_ptr() + ring,
                    (q_last // self.cfg.instruction_slots) & 1,
                )
                self._invalidate_slot(shared, ring, lane)

    @cute.jit
    def worker_loop(self, vm: VMGlobals, model, shared, role: cutlass.Constexpr, worker_id, warp, lane, n):
        """Consume one FIFO using the backend callback selected for this warp."""
        field = {"dependent_loader": tm.T_LOADER, "consumer": tm.T_CONSUMER,
                 "storer": tm.T_STORER, "nondependent_loader": tm.T_LAUNCHER,
                 "worker": None}[role]
        index = 2 * warp if cutlass.const_expr(role == "consumer") else 0
        for q in range(n):
            ring = q % self.cfg.instruction_slots
            if cutlass.const_expr(role == self.cfg.prefetch_role and hasattr(self, "prefetch_window")):
                self.prefetch_window(vm, model, shared, worker_id, q, n, lane)
            slot = self._slot(shared, ring)

            arch.wait(self.hw,
                shared.instruction_arrived.data_ptr() + ring,
                (q // self.cfg.instruction_slots) & 1,
            )

            if cutlass.const_expr(field is not None):
                if lane == 0:
                    self._record(vm, shared, worker_id, q, field, index)
            ctx = self._ctx(vm, shared, slot, worker_id, q, lane, warp)
            if ctx.opcode == 0:
                if cutlass.const_expr(role == "dependent_loader"):
                    # NOP is not "do nothing": it returns ALL pages to the pool.
                    ctx.release_pages(0, self.cfg.num_pages)
                elif cutlass.const_expr(role == "worker"):
                    if warp == 0:
                        ctx.release_pages(0, self.cfg.num_pages)
            else:
                getattr(self.ops, role)(ctx, model)

            # Every worker warp retires the slot, including a NOP.
            cute.arch.sync_warp()
            if lane == 0:
                if cutlass.const_expr(field is not None):
                    self._record(vm, shared, worker_id, q, field, index + 1)
                arch.arrive(self.hw,
                    shared.instruction_finished.data_ptr() + ring
                )

    @cute.kernel
    def kernel(self, vm: VMGlobals, model):
        """One persistent CTA per worker queue (block_idx by default).

        Physical SM IDs can be sparse. With physical_smid=True, allocate
        queue rows for the full %nsmid range.
        """
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        worker_id = (cute.arch.smid() if self.physical_smid else cute.arch.block_idx()[0])

        n = cute.size(vm.instructions, mode=1)
        if cutlass.const_expr(hasattr(self.ops, "queue_length")):
            n = self.ops.queue_length(vm.instructions, worker_id, n)

        shared = SmemAllocator().allocate(self.SharedStorage)
        self._initialize_shared(shared, tid)

        if cutlass.const_expr(hasattr(self.ops, "worker")):
            if warp == self.cfg.total_warps - 1:
                self.controller_loop(vm, model, shared, worker_id, warp, lane, n)
            else:
                self.worker_loop(vm, model, shared, "worker", worker_id, warp, lane, n)
        elif warp < self.cfg.consumer_warps:
            if cutlass.const_expr(hasattr(self.ops, "warpgroup_registers")):
                cute.arch.setmaxregister_increase(self.ops.warpgroup_registers[0])
            self.worker_loop(vm, model, shared, "consumer", worker_id, warp, lane, n)
        else:
            # A backend using this hook places all four management warps in
            # one aligned warpgroup. Donate once, before their roles diverge.
            if cutlass.const_expr(hasattr(self.ops, "warpgroup_registers")):
                cute.arch.setmaxregister_decrease(self.ops.warpgroup_registers[1])
            if warp == self.cfg.consumer_warps:
                self.worker_loop(vm, model, shared, "dependent_loader", worker_id, warp, lane, n)
            elif warp == self.cfg.consumer_warps + 1:
                self.worker_loop(vm, model, shared, "storer", worker_id, warp, lane, n)
            elif warp == self.cfg.consumer_warps + 2:
                self.worker_loop(vm, model, shared, "nondependent_loader", worker_id, warp, lane, n)
            else:
                self.controller_loop(vm, model, shared, worker_id, warp, lane, n)

        cute.arch.sync_threads()

        # Exit stamp: with SPAN alone this is what makes a CTA span measurable.
        if cutlass.const_expr(self.cfg.records(tm.SPAN)):
            if tid == 0:
                tm.record(vm.timings, shared, worker_id, 0, tm.T_EXIT.base)
