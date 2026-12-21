"""Reproduce pinned benchmark package sets in isolated virtual environments."""
import argparse
import ast
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit
import warnings

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

from agent.paths import ROOT, build_root, local_runtime


def _strip_toml_comment(line):
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == '\\':
            escaped = True
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '#' and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_toml_key(token):
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        return ast.literal_eval(token)
    return token


def _parse_toml_value(raw):
    raw = raw.strip()
    if raw == 'true':
        return True
    if raw == 'false':
        return False
    if raw.startswith('"') or raw.startswith("'"):
        return ast.literal_eval(raw)
    if raw.startswith('[') and raw.endswith(']'):
        inner = raw[1:-1].strip()
        if not inner:
            return []
        items = []
        buf = []
        in_single = False
        in_double = False
        escaped = False
        for ch in inner:
            if escaped:
                buf.append(ch)
                escaped = False
                continue
            if in_double and ch == '\\':
                buf.append(ch)
                escaped = True
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                buf.append(ch)
            elif ch == "'" and not in_double:
                in_single = not in_single
                buf.append(ch)
            elif ch == ',' and not in_single and not in_double:
                part = ''.join(buf).strip()
                if part:
                    items.append(_parse_toml_value(part))
                buf = []
            else:
                buf.append(ch)
        part = ''.join(buf).strip()
        if part:
            items.append(_parse_toml_value(part))
        return items
    return int(raw)


def _loads_toml(text):
    """Minimal stdlib TOML loader for reproduction.toml on Python < 3.11 without tomli."""
    data = {}
    section = data
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = _strip_toml_comment(lines[i]).strip()
        i += 1
        if not line:
            continue
        if line.startswith('[') and line.endswith(']'):
            header = line[1:-1].strip()
            parts = []
            buf = []
            in_quote = None
            for ch in header:
                if in_quote:
                    buf.append(ch)
                    if ch == in_quote:
                        in_quote = None
                elif ch in ('"', "'"):
                    in_quote = ch
                    buf.append(ch)
                elif ch == '.':
                    parts.append(_parse_toml_key(''.join(buf)))
                    buf = []
                else:
                    buf.append(ch)
            parts.append(_parse_toml_key(''.join(buf)))
            section = data
            for part in parts:
                section = section.setdefault(part, {})
            continue
        key_raw, sep, val_raw = line.partition('=')
        if not sep:
            raise ValueError(f'Invalid TOML line: {line!r}')
        key = _parse_toml_key(key_raw)
        val_raw = val_raw.strip()
        if val_raw.startswith('[') and not val_raw.endswith(']'):
            chunks = [val_raw]
            while i < len(lines):
                nxt = _strip_toml_comment(lines[i]).strip()
                i += 1
                if not nxt:
                    continue
                chunks.append(nxt)
                if nxt.endswith(']'):
                    break
            val_raw = ' '.join(chunks)
        section[key] = _parse_toml_value(val_raw)
    return data


def load_manifest(path=None):
    target = Path(path) if path is not None else Path(__file__).with_name('reproduction.toml')
    text = target.read_text()
    return tomllib.loads(text) if tomllib is not None else _loads_toml(text)


MANIFEST = load_manifest()


def requirements(gpu, engine, wheel_dir=None):
    profile = MANIFEST['profiles'][f'{gpu}/{engine}']
    deps = list(MANIFEST['common'].get(engine, [])) + list(MANIFEST['pins'][profile])
    cutlass_variant = MANIFEST.get('cutlass', {}).get(profile)
    if cutlass_variant:
        deps += MANIFEST['common'][f'cutlass_{cutlass_variant}']
    if wheel_dir:
        def local(spec):
            name, sep, url = spec.partition(' @ ')
            wheel = Path(wheel_dir) / unquote(Path(urlsplit(url).path).name)
            return name + sep + wheel.resolve().as_uri() if sep else spec
        deps = [local(spec) for spec in deps]
    return profile, deps


def build_install_command(python, profile, *, wheel_dir=None):
    no_deps = MANIFEST.get('no_deps', {}).get(profile, True)
    cmd = ['uv', 'pip', 'install', '--python', str(python)]
    if no_deps:
        cmd.append('--no-deps')
    if wheel_dir:
        cmd += ['--no-index', '--find-links', str(wheel_dir)]
    else:
        cmd += ['--default-index', 'https://pypi.org/simple']
        extra_indexes = MANIFEST.get('extra_indexes', {}).get(profile, [])
        for index in extra_indexes:
            cmd += ['--extra-index-url', index]
        if extra_indexes:
            cmd += ['--index-strategy', 'unsafe-best-match']
    cmd += ['--prerelease', 'allow' if no_deps else 'if-necessary-or-explicit', '-r', '-']
    return cmd


def check_ngc(python, *, strict=False):
    ngc = MANIFEST['ngc']
    probe = 'import torch; print(torch.__version__, torch.version.cuda or "none")'
    try:
        proc = subprocess.run([str(python), '-c', probe], capture_output=True, text=True)
    except OSError as exc:
        raise SystemExit(
            f'Could not execute {python} to verify PyTorch/CUDA ({exc}). '
            f'Select NGC PyTorch 25.06 or a Python 3.12 interpreter with PyTorch via MAGOS_PYTHON.'
        ) from None
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        reason = lines[-1] if lines else f'exit status {proc.returncode}'
        raise SystemExit(
            f'{python} could not import torch ({reason}). '
            f'This environment inherits PyTorch/CUDA from the host interpreter '
            f'(published NGC reference: torch {ngc["torch_prefix"]}*, CUDA {ngc["cuda"]}); '
            f'run inside nvcr.io/nvidia/pytorch:25.06-py3 or select a Python 3.12 interpreter with PyTorch via MAGOS_PYTHON.'
        )
    parts = proc.stdout.strip().split()
    if len(parts) != 2:
        raise SystemExit(
            f'Unexpected torch probe output from {python}: {proc.stdout.strip()!r}. '
            f'Select NGC PyTorch 25.06 or a Python 3.12 interpreter with PyTorch via MAGOS_PYTHON.'
        )
    version, cuda = parts
    if not version.startswith(ngc['torch_prefix']) or cuda != ngc['cuda']:
        msg = (
            f'{python} has torch {version}, CUDA {cuda} '
            f'(published NGC reference uses {ngc["torch_prefix"]}*, CUDA {ngc["cuda"]}).'
        )
        if strict:
            raise SystemExit(
                f'{msg} Select NGC PyTorch 25.06 with MAGOS_PYTHON or omit --strict-ngc to continue with host PyTorch/CUDA.'
            )
        warnings.warn(f'{msg} Continuing with host PyTorch/CUDA.', RuntimeWarning, stacklevel=2)


def setup(gpu, engine, *, strict_ngc=False, wheel_dir=None):
    local_runtime()
    wheels = wheel_dir or os.getenv('MAGOS_WHEEL_DIR')
    project = ROOT / 'envs' / gpu / engine
    if (project / 'uv.lock').is_file():
        subprocess.run(['uv', 'sync', '--locked', '--project', project,
                        '--python', os.getenv('PYTHON310', '3.10')], check=True)
        return
    try:
        profile, deps = requirements(gpu, engine, wheels)
    except KeyError:
        raise SystemExit(f'Unsupported environment {gpu}/{engine}') from None
    if sys.version_info[:2] != (3, 12):
        raise SystemExit('Select a Python 3.12 interpreter with MAGOS_PYTHON or PYTHON312')
    ngc = engine not in ('sglang', 'vllm')
    if ngc:
        check_ngc(sys.executable, strict=strict_ngc)
    link = project / '.venv'
    link.parent.mkdir(exist_ok=True, parents=True)
    venv = link if link.exists() else build_root() / 'envs' / profile
    python = venv / 'bin/python'
    if not python.is_file():
        subprocess.run(['uv', 'venv', '--python', sys.executable,
                        *(['--system-site-packages'] if ngc else []), venv], check=True)
    cmd = build_install_command(python, profile, wheel_dir=wheels)
    subprocess.run(cmd, input='\n'.join(deps), text=True, check=True)
    if ngc:
        check_ngc(python, strict=strict_ngc)
    if not link.exists():
        link.symlink_to(os.path.relpath(venv, link.parent), target_is_directory=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu')
    parser.add_argument('engine')
    parser.add_argument('--strict-ngc', action='store_true',
                        help='Require exact NGC PyTorch 25.06 base image versions')
    parser.add_argument('--wheel-dir', default=None,
                        help='Local directory of pre-downloaded wheels (or set MAGOS_WHEEL_DIR)')
    args = parser.parse_args(argv)
    setup(args.gpu, args.engine, strict_ngc=args.strict_ngc, wheel_dir=args.wheel_dir)


if __name__ == '__main__':
    main()
