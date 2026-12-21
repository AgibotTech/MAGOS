"""Host-side view of Hazy's published single-partition latency DAG and RR FIFOs."""
import json
import sys
from types import SimpleNamespace

from agent.dag import Graph, Task
from agent.paths import local_runtime
from Megatemplate.hardware import load_hardware


def load():
    root = local_runtime()
    sys.path.insert(0, str(root / "third_party/hazy"))
    try:
        from megakernels.demos.latency.scheduler import make_dag
        from megakernels.scheduler import round_robin_assign_to_sms
    finally:
        sys.path.pop(0)

    dims = json.loads((root / "megakernel_models/llama32_1b/hf_config.json").read_text())
    workers = load_hardware("h100").device.sm_count
    # Shape-only fields consumed by upstream make_dag, from latency.make_globals.
    g = SimpleNamespace(**dims, num_kv_heads=dims["num_key_value_heads"], sm_count=lambda: workers,
                        skip_attn_reduction=True, qkv_block_size=16, o_proj_block_size=16,
                        up_gate_proj_block_size=16, down_proj_block_size=16, lm_head_block_size=16)
    nodes, _ = make_dag(g)
    ids = {id(node): i for i, node in enumerate(nodes)}
    parents = [tuple(sorted(ids[id(parent)] for parent in node.dependencies)) for node in nodes]
    tasks = []
    for i, node in enumerate(nodes):
        ins = node.instruction
        layer = getattr(ins, "layer_idx", g.num_hidden_layers)
        tasks.append(Task(i, ins.opcode(), tuple(ins.serialize()), group=(layer, ins.opcode())))

    def task_bytes(context):
        # Upstream costs count BF16 matrix weights or both historical/current K and V.
        # Add logical activation, norm and output payload once per instruction.
        g.pos_id = context
        result = []
        for node in nodes:
            ins = node.instruction
            elements = ins.cost(g)
            op = ins.opcode()
            if op == 2:
                query = g.head_dim * g.num_attention_heads // g.num_kv_heads
                extra = 2 * query  # Q read and attention output write
            elif op == 5:
                extra = 2 * g.hidden_size + len(ins.block_idxs) * g.up_gate_proj_block_size
            elif op in (4, 6):
                extra = g.hidden_size + 2 * (ins.end_block_idx - ins.start_block_idx) * 16
            else:
                rows = (ins.end_output_block_idx - ins.start_output_block_idx) * 16
                extra = 2 * g.hidden_size + rows
            result.append(2 * (elements + extra))
        return result

    queues = round_robin_assign_to_sms(range(len(nodes)), workers)
    return Graph(tasks, parents, task_bytes(0), {}), queues, task_bytes
