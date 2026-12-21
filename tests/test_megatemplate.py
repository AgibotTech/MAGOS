"""Core CPU invariants for Megatemplate hardware profiles, VM layout, headers, and collectives."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import pytest

from Megatemplate import hardware, timing_schema as tm
from Megatemplate.collective_graph import CollectiveOutput, build_collective_graph
from Megatemplate.instruction import Instruction, LaunchViews, Signal, VMConfig, Wait, header, parse_header


def test_hardware_profiles_and_device_checks(monkeypatch):
    for name in ("h100", "rtx4090d", "rtx5090"):
        p = hardware.load_hardware(name)
        assert p.name == name and p.device.sm_count > 0 and p.device.smem_per_block_optin_bytes > 0
    hw = hardware.load_hardware("rtx4090d")
    dev = dict(name="RTX 4090", compute_capability=hw.device.compute_capability,
               sm_count=hw.device.sm_count + 14, smem_per_block_optin_bytes=hw.device.smem_per_block_optin_bytes)
    monkeypatch.setattr(hardware, "_query_cuda_device", lambda ordinal=0: dev)
    with pytest.warns(RuntimeWarning, match=f"{dev['sm_count']} SMs"):
        assert hardware.check_current_device(hw) == dev
    with pytest.raises(RuntimeError, match=f"sm_count={hw.device.sm_count}"):
        hardware.check_current_device(hw, exact_sm_count=True)
    for bad, msg in ((dict(dev, sm_count=hw.device.sm_count - 1), f"at least {hw.device.sm_count} SMs"),
                     (dict(dev, compute_capability=(9, 0)), "compute_capability")):
        monkeypatch.setattr(hardware, "_query_cuda_device", lambda ordinal=0, b=bad: b)
        with pytest.raises(RuntimeError, match=msg):
            hardware.check_current_device(hw)


def test_vm_config_auto_pool_and_validation():
    hw = hardware.load_hardware("h100")
    cfg = VMConfig.for_hardware(hw, page_bytes=113, scratch_bytes={1: 0, 2: 9})
    assert cfg.scratch_bytes == 9 and cfg.num_pages > 32 and cfg.page_alignment == 1
    assert cfg.smem_bytes <= hw.device.smem_per_block_optin_bytes
    assert replace(cfg, num_pages=cfg.num_pages + 1).smem_bytes > hw.device.smem_per_block_optin_bytes
    for bad, msg in (({"instruction_slots": 3}, "power of two"),
                     ({"consumer_warps": 4, "timing": tm.ROLES, "timing_words": 16}, "timing_words"),
                     ({"consumer_warps": 2, "smid_word": tm.T_SIGNAL.base}, "overlaps")):
        with pytest.raises(ValueError, match=msg):
            VMConfig(num_pages=1, page_bytes=64, **bad)


def test_instruction_header_and_launch_views():
    assert Instruction(7, (1, 2)).encode(width=5) == [7, 1, 2, 0, 0]
    with pytest.raises(ValueError, match="int32"):
        Instruction(1, (1 << 31,)).encode(width=4)
    waits, sig = [Wait(i * 50, 2, 39) for i in range(5)], Signal(300, 2)
    assert parse_header((1, *header(waits, sig, wait_slots=6)), wait_slots=6) == (waits, sig)
    assert parse_header((1, *header())) == ([], None)
    calls, q, t = [], object(), object()
    views = LaunchViews(lambda x: (calls.append(x), x)[1])
    views.prepare(q, t)
    views.prepare(q, t, capturing=True)
    assert len(calls) == 2
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        views.prepare(object(), t, capturing=True)


def test_collective_graph_and_timing_schema():
    assert tm.enables(tm.FINE, tm.ROLES) and not tm.enables(tm.SPAN, tm.ROLES)
    assert tm.required_words(4) == tm.T_CONSUMER.base + 8
    inst = lambda op, w=(), s=None, pub=0: SimpleNamespace(opcode=op, encode=lambda: Instruction(op, (*header(w, s), pub)))
    ops = [inst(1, s=Signal(0, 1), pub=10), inst(1, s=Signal(0, 1), pub=10), inst(2, w=(Wait(10, 1),))]
    out = CollectiveOutput((0, 1), 0, 2, 10, 1, "last_arriver", 1 + len(header()))
    assert build_collective_graph(ops, [out]).parents == ((), (), (0, 1))
    with pytest.raises(ValueError, match="collective publications"):
        build_collective_graph([*ops[:2], inst(2, w=(Wait(10, 2),))], [out])
