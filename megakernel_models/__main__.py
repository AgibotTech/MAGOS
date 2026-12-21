"""MAGOS CLI: download checkpoints, generate text, benchmark assets, and run agent tools."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import Engine, download


def _run_hw(argv: list[str]) -> None:
    from Megatemplate.hardware import _detect_yaml, check_current_device, load_hardware

    parser = argparse.ArgumentParser(prog="magos hw", description="Detect or check CUDA hardware profiles.")
    sub = parser.add_subparsers(dest="action", required=True)
    detect = sub.add_parser("detect", help="print hardware YAML for a CUDA device")
    detect.add_argument("ordinal", nargs="?", type=int, default=0)
    check = sub.add_parser("check", help="verify the current device matches a profile")
    check.add_argument("profile")
    check.add_argument("--ordinal", type=int, default=0)
    check.add_argument("--exact-sm-count", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "detect":
        print(_detect_yaml(args.ordinal), end="")
        return
    dev = check_current_device(load_hardware(args.profile), args.ordinal, exact_sm_count=args.exact_sm_count)
    print(f"{args.profile}: compatible with {dev['name']} ({dev['sm_count']} SMs)")


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    command = raw[0] if raw else None

    if command in ("trace", "schedule", "log"):
        from agent.__main__ import main as agent_main
        return agent_main(raw)
    if command == "hw":
        return _run_hw(raw[1:])
    if command == "benchmark" or (
        command and not command.startswith("-") and command not in ("generate", "download", "reference")
    ):
        from .baselines.__main__ import main as benchmark_main
        return benchmark_main(raw[1:] if command == "benchmark" else raw)

    parser = argparse.ArgumentParser(prog="magos", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("download", help="download a checkpoint by model alias or HF repo ID")
    fetch.add_argument("model", help="MAGOS model alias (e.g. qwen3_06b) or HF repo ID (e.g. Qwen/Qwen3-0.6B)")
    fetch.add_argument("--revision", help="optional commit SHA or tag")
    fetch.add_argument("--output", type=Path, help="optional local directory (defaults to HF_HOME cache)")
    fetch.add_argument("--full", action="store_true", help="include vision/MTP shards for multimodal repos")

    reference = commands.add_parser("reference", help="capture HF logits for an asset's fixed inputs")
    reference.add_argument("asset", type=Path, help="asset directory containing config.yaml and baselines/inputs.json")
    reference.add_argument("--model", help="local checkpoint, cached alias or cached HF repo ID (default: asset alias)")
    reference.add_argument("--force", action="store_true", help="replace existing reference logits after capture")

    generate = commands.add_parser("generate", help="run HF or replace decode with a megakernel asset")
    generate.add_argument("model", help="model alias, HF repo ID, or local checkpoint directory")
    generate.add_argument("--asset", type=Path, help="megakernel asset directory")
    generate.add_argument("--prompt", action="append", required=True, help="input prompt (repeatable)")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--revision", help="optional checkpoint revision")

    commands.add_parser("benchmark", help="run a published megakernel or baseline benchmark")
    commands.add_parser("trace", help="inspect warp traces and stall chains")
    commands.add_parser("schedule", help="check, build, or search worker queues")
    commands.add_parser("log", help="record optimization proposals")
    commands.add_parser("hw", help="detect or check CUDA hardware profiles")

    args = parser.parse_args(raw)
    if args.command == "download":
        print(download(args.model, revision=args.revision, output=args.output, text_only=not args.full))
        return
    if args.command == "reference":
        from .reference import generate_reference

        try:
            print(generate_reference(args.asset, model=args.model, force=args.force))
        except (OSError, ImportError, ValueError, RuntimeError, KeyError) as exc:
            reference.exit(1, f"magos reference: {exc}\n")
        return
    opts = {"revision": args.revision} if args.revision else {}
    engine = Engine.from_pretrained(args.model, asset=args.asset, **opts)
    try:
        for text in engine.generate(args.prompt, args.max_new_tokens):
            print(text)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
