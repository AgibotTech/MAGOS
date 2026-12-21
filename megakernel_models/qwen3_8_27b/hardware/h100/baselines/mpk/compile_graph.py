"""Compile the full 64-layer graph without initializing GPU weights or executing it."""
from agent.paths import local_runtime
from megakernel_models.config import resolve_checkpoint

local_runtime()

import argparse
import json
from pathlib import Path
import subprocess
import sysconfig

import torch
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from transformers import AutoConfig, Qwen3_5ForCausalLM
from mirage.kernel import get_key_paths
from mirage.mpk.persistent_kernel import HARD_CODE, get_compile_command
from megakernel_models.baselines.h100 import common
from .decode import Decode


class ShapeGraph(Decode):
    def attach(self, tensor, name):
        # MPK registers one pointer per named binding during codegen; CPU placeholders supply strides/dtype.
        with unset_fake_temporarily():
            placeholder = torch.empty(tensor.shape, dtype=tensor.dtype, device='cpu')
            return self.pk.attach_input(placeholder, name=name)


def compile_graph(batch, output, model='qwen3_8_27b'):
    if torch.cuda.get_device_capability() != (9, 0):
        raise ValueError('Compile this graph on an SM 9.0 Hopper GPU')
    path = resolve_checkpoint(model)
    raw_cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg = getattr(raw_cfg, 'text_config', raw_cfg)
    with torch.device('meta'):
        model_obj = Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16)
    with torch.inference_mode(), FakeTensorMode(allow_non_fake_inputs=True):
        engine = ShapeGraph(model_obj, batch, max(common.CONTEXTS))
    pk = engine.pk
    graph = pk.kn_graph.generate_task_graph(num_gpus=1, my_gpu_id=0)
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'test_rank0.cu'
    source.write_text(graph['cuda_code'] + HARD_CODE)
    (output / 'task_graph_rank0.json').write_text(graph['json_file'])
    root, includes, deps = get_key_paths()
    command = get_compile_command(
        mpk=pk, target_cc=pk.target_cc, cc='nvcc', file_name=str(source),
        py_include_dir=sysconfig.get_path('include'), mirage_home_path=root,
        mirage_inc_path=includes, mirage_deps_path=deps, nvshmem_inc_path=None,
        nvshmem_lib_path=None, mpi_inc_path=None, mpi_lib_path=None,
        py_so_path=str(output / 'decode.so'), profiling=False, use_nvshmem=False,
        num_workers=pk.num_workers, num_local_schedulers=pk.num_local_schedulers,
        num_remote_schedulers=0, use_cutlass_kernel=pk.use_cutlass_kernel)
    subprocess.run(command, check=True)
    tasks = json.loads(graph['json_file'])['all_tasks']
    common.write(output / 'compile.json', dict(status='compiled', bindings='shape_only',
                 architecture='sm_90a', batch=batch, layers=len(model_obj.model.layers),
                 max_seq_length=pk.max_seq_length, tasks=len(tasks),
                 workers=pk.num_workers, schedulers=pk.num_local_schedulers))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, required=True, choices=common.BATCHES)
    parser.add_argument('--model', default='qwen3_8_27b', help='Checkpoint path, alias, or HF repo ID')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compile_graph(args.batch, args.output.resolve(), args.model)
