"""Search Ada batch-eight baseline configs serially and confirm the fastest."""
import argparse
import json
import os
from pathlib import Path
from statistics import geometric_mean
import subprocess
import sys

from agent.paths import BUILD, ROOT


def configurations(engine):
    if engine == 'sglang':
        backends = ['flashinfer', 'triton']
    else:
        backends = ['FLASHINFER', 'TRITON_ATTN', 'FLASH_ATTN']
    for backend in backends:
        yield backend, True, True
    yield backends[0], False, True
    yield backends[0], False, False
    if engine == 'vllm':
        yield backends[0], True, False


def _python_for(engine):
    override = os.getenv('MAGOS_PYTHON')
    if override:
        return str(Path(override).expanduser().absolute())
    venv_python = ROOT / 'envs/rtx4090d' / engine / '.venv/bin/python'
    return str(venv_python) if venv_python.is_file() else sys.executable


def trial(asset, engine, config, directory, rounds, reps, model=None):
    backend, compile_enabled, graph_enabled = config
    flags = ['--backend', backend, '--compile' if compile_enabled else '--no-compile',
             '--graph' if graph_enabled else '--no-graph']
    if model is not None:
        flags.extend(['--model', str(model)])
    cmd = [_python_for(engine), '-m', f'megakernel_models.baselines.rtx4090d.{engine}', '--asset', str(asset),
           *flags, '--rounds', str(rounds), '--reps', str(reps), '--output', str(directory)]
    with directory.with_suffix('.log').open('x') as log:
        subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, UV_CACHE_DIR=str(BUILD / 'cache/uv')),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    data = json.loads((directory / 'results.json').read_text())
    rows = data['results']
    assert [r['context'] for r in rows] == [16, 128, 1024, 8192]
    assert all(r['replay_exact'] and r['numerics']['finite'] for r in rows)
    return geometric_mean(r['gpu_decode_us'] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset', type=Path)
    parser.add_argument('engine', choices=['vllm', 'sglang'])
    parser.add_argument('output', type=Path, help='new scratch directory')
    parser.add_argument('--model', default=None, help='Checkpoint path, alias, or HF repo ID')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scores = []
    for config in configurations(args.engine):
        backend, compile_enabled, graph_enabled = config
        name = f'{backend}-compile{int(compile_enabled)}-graph{int(graph_enabled)}'
        score = trial(args.asset.resolve(), args.engine, config, (args.output / name).resolve(), 3, 15, args.model)
        scores.append((score, config))
    scores.sort()
    (args.output / 'ranking.json').write_text(json.dumps(scores, indent=2) + '\n')
    trial(args.asset.resolve(), args.engine, scores[0][1], (args.output / 'confirm').resolve(), 5, 31, args.model)


if __name__ == '__main__':
    main()
