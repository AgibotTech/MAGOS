"""Resolve and launch a benchmark command from an asset and launch.toml."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import shutil
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from agent.paths import BUILD, ROOT
from megakernel_models import Asset

MANIFEST = tomllib.loads(Path(__file__).with_name("launch.toml").read_text())


def prepare_environment(gpu, engine, python):
    """Configure process environment variables for the selected benchmark runner."""
    launch = MANIFEST["launch"][gpu]
    env = os.environ
    env.update(PYTHONDONTWRITEBYTECODE="1", UV_CACHE_DIR=str(BUILD / "cache/uv"))
    if (python.parent.parent / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(python.parent.parent)
    env.update(launch.get("env", {}))
    if engine in ("megakernel", "mpk"):
        for name, value in launch.get("native_env", {}).items():
            env.setdefault(name, value)
        if "CUDA_HOME" not in env and (nvcc := shutil.which("nvcc")):
            env["CUDA_HOME"] = str(Path(nvcc).resolve().parents[1])
    if engine in launch.get("toolkit", ()):
        if "CUDA_HOME" not in env and (nvcc := shutil.which("nvcc")):
            env["CUDA_HOME"] = str(Path(nvcc).resolve().parents[1])
        if "CUDA_HOME" not in env:
            raise SystemExit("Set CUDA_HOME or put nvcc on PATH")
        env["PATH"] = str(Path(env["CUDA_HOME"]) / "bin") + os.pathsep + env["PATH"]
    env["PATH"] = str(python.parent) + os.pathsep + env["PATH"]


def external_flags(asset, engine, backend):
    flags = shlex.split(asset.config["benchmark"][engine])
    if backend:
        names = {"TRITON_ATTN": "triton", "FLASHINFER": "flashinfer"}
        if engine == "vllm":
            names = {key: key for key in (*names, "FLASH_ATTN")}
        key = "--attention-backend" if "--attention-backend" in flags else "--backend"
        if backend.upper() not in names or key not in flags:
            raise ValueError("unsupported attention backend override")
        flags[flags.index(key) + 1] = names[backend.upper()]
    return flags


def _default_model_ref(asset):
    try:
        return asset.checkpoint
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return asset.model


def command(asset, engine, output, contexts=None, backend=None, model=None):
    """Resolve benchmark command arguments without importing GPU packages."""
    spec = asset.config.get("benchmark", {})
    launch = MANIFEST["launch"][asset.hardware]
    if engine not in asset.engines:
        raise ValueError(f"unsupported engine {engine} for {asset.path}")
    external = engine in ("vllm", "sglang")
    if backend and not external:
        raise ValueError("--backend requires vLLM or SGLang")
    if contexts and not set(contexts).issubset(asset.contexts):
        raise ValueError(f"choose contexts from {asset.contexts}")
    flags = external_flags(asset, engine, backend) if external else []
    runner = spec.get("runner") or launch["external" if external else engine]
    entry = MANIFEST["commands"][runner]
    if "batch" in entry and (entry["batch"] != asset.batch or not (asset.path / "baselines/hf_reference.pt.gz").is_file()):
        raise ValueError(f"{engine} requires published batch {entry['batch']} references")
    if engine == "megakernel" and not (asset.path / "plan.json").is_file():
        raise ValueError(f"missing published plan in {asset.path}")
    project = spec.get("environments", {}).get(engine, engine)
    if engine == "megakernel":
        project = spec.get("environment", asset.config.get("environment", project))
    module = entry.get("module", f"megakernel_models.baselines.{asset.hardware}.{engine}")
    if engine == "megakernel":
        module = spec.get("module", module)
    tokens = entry["args"].split()
    if model is not None and Path(model).expanduser().is_dir():
        model = Path(model).expanduser().resolve()
    model_value = str(model) if model is not None else (_default_model_ref(asset) if "{model}" in tokens else None)
    fields = dict(root=ROOT, asset=asset.path, model=model_value, batch=asset.batch,
                  package=asset.package, backend=asset.backend, engine=engine,
                  output=output, warmup=spec.get("warmup", 3))
    if contexts and not any("context" in token for token in tokens):
        raise ValueError(f"{runner} replays all published contexts together")
    if "{context}" in tokens and contexts and len(contexts) != 1:
        raise ValueError("select one context or omit the option to run all")
    groups = {"{contexts}": contexts or asset.contexts,
              "{context}": ["--context", *contexts] if contexts else [],
              "{optional_contexts}": ["--contexts", *contexts] if contexts else [],
              "{optional_model}": ["--model", str(model)] if model is not None else []}
    args = []
    for token in tokens:
        args.extend(groups[token] if token in groups else [token.format(**fields)])
    override = os.getenv("MAGOS_PYTHON")
    venv_python = ROOT / "envs" / asset.hardware / project / ".venv/bin/python"
    if override:
        python = Path(override).expanduser().absolute()
    elif venv_python.is_file():
        python = venv_python
    else:
        python = Path(sys.executable)
    return [str(python), "-m", module.format(**fields), *map(str, args + flags)], project


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("asset", type=Path)
    cli.add_argument("engine", nargs="?", default="megakernel")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--contexts", nargs="+", type=int)
    group.add_argument("--context", type=int)
    cli.add_argument("--backend")
    cli.add_argument("--model", help="Checkpoint path, model alias, or Hugging Face repo ID")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--print-command", action="store_true")
    cli.add_argument("--exclusive-gpu", action="store_true")
    args = cli.parse_args(argv)
    try:
        asset = Asset(args.asset)
        directory = BUILD / "runs" / asset.hardware / asset.model / f"batch{asset.batch}" / args.engine
        output = args.output.absolute() if args.output else directory / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        contexts = [args.context] if args.context is not None else args.contexts
        cmd, project = command(asset, args.engine, output, contexts, args.backend, model=args.model)
        if args.exclusive_gpu:
            if asset.config.get("benchmark", {}).get("runner") != "latency":
                cli.error("--exclusive-gpu requires the H100 Llama latency runner")
            cmd.append("--exclusive-gpu")
    except (KeyError, OSError, ValueError) as error:
        cli.error(str(error))
    print(shlex.join(cmd), flush=True)
    if args.print_command:
        return
    needs_reference = cmd[2] in {
        "megakernel_models.baselines.rtx4090d.megakernel",
        "megakernel_models.baselines.rtx5090.megakernel",
        "megakernel_models.baselines.mpk",
        "megakernel_models.qwen3_5_4b.hardware.rtx5090.benchmark",
        "megakernel_models.llama32_1b.hardware.h100.benchmark",
        "megakernel_models.qwen3_8_27b.hardware.h100.baselines.mpk.benchmark",
    } or (args.engine in ("vllm", "sglang") and cmd[2].startswith("megakernel_models.baselines."))
    if needs_reference and not (asset.path / "baselines/hf_reference.pt.gz").is_file():
        capture = ["magos", "reference", str(args.asset)]
        if args.model is not None:
            capture.extend(["--model", args.model])
        cli.error(f"Missing hf_reference.pt.gz. Run `{shlex.join(capture)}` in the HF environment first.")
    if not Path(cmd[0]).is_file():
        cli.error(f"Python interpreter not found: {cmd[0]} (create with envs/setup.sh {asset.hardware} {project} or set MAGOS_PYTHON)")
    if (ROOT / "megakernel_models").is_dir():
        os.chdir(ROOT)
    prepare_environment(asset.hardware, args.engine, Path(cmd[0]))
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
