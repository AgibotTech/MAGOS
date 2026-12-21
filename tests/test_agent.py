"""Core CPU invariants for agent DAG validation, scheduling, tracing/Nsight, and logging."""
from __future__ import annotations

import csv
import json
import os
import tarfile
import pytest

from agent.cost import cost_candidates, mean_task_bytes, rebase_cost_model, task_costs
from agent.dag import Graph, Task, load, round_robin, save, validate
from agent.log import record_proposal
from agent.nsight import align_action, ncu_action
from agent.paths import build_root, local_runtime
from agent.schedule import critical_path_ranks, rank_plan, run_search
from agent.trace import summarize


def _csv(path, rows):
    with path.open("w", newline="") as out:
        csv.writer(out).writerows(rows)


def test_dag_roundtrip_and_cycle_validation(tmp_path):
    g = Graph.from_edges([Task(i, 1) for i in range(4)], [(1, 2), (0, 2), (0, 3), (1, 3)])
    assert g.edges == 4 and g.parents[2] is g.parents[3] and list(g.children(1)) == [2, 3]
    for name in ("dag.json", "dag.json.xz"):
        save(tmp_path / name, g)
        assert load(tmp_path / name) == g
    cg = Graph([Task(i, 1) for i in range(5)], [(4,), (), (1,), (), (3,)])
    with pytest.raises(ValueError, match="DAG \\+ FIFO cycle: 4 --FIFO worker 1\\[0->1\\]--> 1 --DAG--> 2"):
        validate(cg, [[2, 3], [4, 1], [0]])
    validate(cg, [[3, 2], [4, 1], [0]])
    for bad in ([[0], [1]], [[0, 0], [1, 2]], [[True], [1, 2]]):
        with pytest.raises(ValueError):
            validate(Graph([Task(i, 1) for i in range(3)], [(), (), ()]), bad)


def test_costs_and_scheduling(tmp_path):
    g = Graph([Task(i, op, group=(ly, op)) for i, (op, ly) in enumerate([(1, 0), (1, 0), (2, 0), (1, 1)])], [()] * 4)
    b = mean_task_bytes(g, [[0, 8, 2, 12], [4, 12, 2, 12]])
    (spec := tmp_path / "costs.json").write_text(json.dumps({"global": {"1": [2, 3]}, "layers": {"1": {"1": 4}}}))
    assert [task_costs(g, b, m) for m in cost_candidates([str(spec)])] == [[4, 20, 2, 48], [6, 30, 2, 48]]
    rebased = rebase_cost_model(g, [4, 4, 2, 8], {"base": "unit", "global": {"1": 4}, "layers": {"1": {"1": 8}}}, g)
    assert rebased["base"] == "bytes" and rebased["layers"]["1"]["1"] == 1.0
    dag = Graph([Task(i, 1) for i in range(3)], [(), (), (1,)])
    assert critical_path_ranks(dag, [1, 1, 1]) == [1, 2, 1] and rank_plan(dag, 2, [1, 1, 1]) != round_robin(dag, 2)
    seen, out = [], tmp_path / "search"
    best = run_search(dag, [[0], [1, 2]], None, cost_candidates(["unit", "unit"]),
                      lambda q: (seen.append(q), {"score": 1 / len(seen)})[1], out)
    assert best["cost_spec"] == {"base": "unit"} and len(seen) == 2
    assert json.loads((out / "best_plan.json").read_text())["queues"] == rank_plan(dag, 2, [1, 1, 1])


def test_trace_and_nsight_parsing(tmp_path):
    g = Graph([Task(i, 1) for i in range(4)], [(), (), (), (0, 1)])
    _csv(tmp_path / "instructions.csv", [
        ["instruction_id", "opcode", "worker", "queue_index", "dep_wait_begin_us", "dep_ready_us", "signal_publish_us"],
        [0, 1, 0, 0, "", "", 7], [2, 1, 0, 2, "", "", ""], [3, 1, 0, 3, 5, 12, ""],
    ])
    wait, = summarize(tmp_path, g, [[0, 1, 2, 3]], 128, [6, 8])["longest_observed_role_intervals"]["dependency"]
    assert (wait["parent_count"], wait["observed_parent_signals"], wait["overlap_us"]) == (2, 1, 2)
    with pytest.raises(ValueError, match="trace does not match"):
        summarize(tmp_path, g, [[0, 2, 1, 3]], 128, None)

    _csv(ncu := tmp_path / "ncu.csv", [
        ["ID", "Kernel Name", "dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum"],
        ["", "", "Gbyte", "Mbyte", "ms"], ["1", "decode", 1, 100, 2],
    ])
    assert ncu_action(ncu, "decode", None)["dram_GB_s"] == 550
    s = (1 << 60) + 51
    pm = {f"pmsampling:dram__bytes_{k}.sum": dict(ids=[s + i * 1000 for i in range(4)], values=[1000] * 4, unit="byte")
          for k in ("read", "write")}
    pm.update(profiler__timestamp_workload_start_0={"ids": [s]}, profiler__timestamp_workload_end_0={"ids": [s + 3000]},
              profiler__replayer_passes={"aggregate": 1})
    meta = dict(origin_globaltimer_ns=str(s + 100), span_us=2.8)
    samples, info = align_action(dict(name="decode", metrics=pm), meta)
    assert info["clock_halfwidth_us"] == 0.1 and samples[0]["software_sample_us"] == 0.9
    pm["profiler__replayer_passes"]["aggregate"] = 2
    with pytest.raises(ValueError, match="single replay"):
        align_action(dict(name="decode", metrics=pm), meta)


def test_local_runtime_and_proposal_log(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGOS_BUILD_DIR", str(tmp_path / "b"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert build_root() == tmp_path / "b"
    local_runtime()
    assert os.environ["HF_HOME"] == str(tmp_path / "hf") and "HF_HUB_CACHE" not in os.environ
    work = tmp_path / "work"
    (work / "code/__pycache__").mkdir(parents=True)
    (work / "code/a.py").write_text("v1")
    (work / "code/__pycache__/a.pyc").write_bytes(b"pyc")
    for i in range(5):
        row = record_proposal(work, dict(id=f"p{i}", type="operator", idea=f"idea {i}"))
    record_proposal(work, dict(id="p4", status="measured"))
    assert len((work / "log.jsonl").read_text().splitlines()) == 5
    with tarfile.open(work / row["snapshot"]) as arc:
        assert arc.extractfile("code/a.py").read() == b"v1"
        assert all("__pycache__" not in m.name and not m.uname for m in arc)
