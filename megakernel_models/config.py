"""Resolve published targets, checkpoints, and decoder dimensions without GPU imports."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
import json
import os
from pathlib import Path

import yaml

from agent.paths import ROOT, local_runtime
from .spec import ModelSpec

MODELS = Path(__file__).parent
_NON_TEXT_PREFIXES = ("model.visual.", "visual.", "mtp.")


def manifest(name: str) -> dict:
    """Read the publisher ID, optional revision, and target metadata."""
    if not name or Path(name).name != name:
        raise ValueError(f"invalid model name {name!r}")
    return yaml.safe_load((MODELS / name / "model.yaml").read_text(encoding="utf-8"))


def _is_alias(ref: str | os.PathLike) -> bool:
    return isinstance(ref, str) and bool(ref) and Path(ref).name == ref and (MODELS / ref / "model.yaml").is_file()


def _is_repo_id(ref: str | os.PathLike) -> bool:
    if not isinstance(ref, str):
        return False
    if ref.startswith((".", "/", "~")) or "\\" in ref:
        return False
    parts = ref.split("/")
    return len(parts) == 2 and all(parts)


def validate_checkpoint_dir(path: Path | str, *, text_only: bool = True) -> Path:
    """Verify config.json and required safetensors shards exist and are non-empty."""
    directory = Path(path).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"missing checkpoint directory: {directory}")
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(f"missing config.json in checkpoint directory: {directory}")
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        required = sorted({
            shard
            for key, shard in weight_map.items()
            if not (text_only and key.startswith(_NON_TEXT_PREFIXES))
        })
        missing = [
            shard
            for shard in required
            if not (directory / shard).is_file() or (directory / shard).stat().st_size == 0
        ]
        if missing:
            preview = ", ".join(missing[:4])
            more = f" (+{len(missing) - 4} more)" if len(missing) > 4 else ""
            raise FileNotFoundError(
                f"incomplete checkpoint in {directory}: missing {len(missing)} shard(s): {preview}{more}"
            )
        return directory
    shards = [p for p in directory.glob("*.safetensors") if p.is_file() and p.stat().st_size > 0]
    if not shards:
        raise FileNotFoundError(f"incomplete checkpoint in {directory}: no non-empty .safetensors files")
    return directory


def _manifest_revision(repo_id: str) -> str | None:
    for path in sorted(MODELS.glob("*/model.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if spec.get("model_id") == repo_id and spec.get("revision"):
            return str(spec["revision"])
    return None


def _hub_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except Exception:
        HF_HUB_CACHE = None
    if HF_HUB_CACHE:
        return Path(HF_HUB_CACHE).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _cached_hub_snapshot(repo_id: str) -> Path | None:
    snapshots = _hub_cache_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = [p for p in snapshots.iterdir() if p.is_dir() and (p / "config.json").is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for candidate in candidates:
        try:
            validate_checkpoint_dir(candidate)
            return candidate
        except FileNotFoundError:
            continue
    return candidates[0]


def _resolve_hub(repo_id: str, *, revision: str | None = None, allow_download: bool = False) -> Path:
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
    local_only = offline or not allow_download
    try:
        resolved = snapshot_download(repo_id, revision=revision, local_files_only=local_only)
        return Path(resolved)
    except Exception as exc:
        if revision is None and local_only:
            pinned = _manifest_revision(repo_id)
            if pinned:
                try:
                    return Path(snapshot_download(repo_id, revision=pinned, local_files_only=True))
                except Exception:
                    pass
            cached = _cached_hub_snapshot(repo_id)
            if cached is not None:
                return cached
        raise FileNotFoundError(
            f"checkpoint {repo_id!r} not found in local Hugging Face cache; "
            f"run `magos download {repo_id}` or pass a local directory"
        ) from exc


def checkpoint(
    ref: str | os.PathLike,
    *,
    revision: str | None = None,
    allow_download: bool = False,
    verify_shards: bool = True,
) -> Path:
    """Resolve a local directory, MAGOS model alias, or HF Hub repo ID to a local Path."""
    candidate = Path(ref).expanduser()
    if candidate.is_dir():
        if verify_shards:
            validate_checkpoint_dir(candidate)
        return candidate.resolve()

    if _is_alias(ref):
        alias = str(ref)
        incomplete_error: FileNotFoundError | None = None
        search_dirs: list[Path] = []
        model_dir = os.environ.get("MAGOS_MODEL_DIR")
        if model_dir:
            base = Path(model_dir).expanduser()
            search_dirs.extend((base / alias / "model", base / alias))
        search_dirs.append(ROOT / "HFmodel" / alias / "model")

        for folder in search_dirs:
            if not (folder / "config.json").is_file():
                continue
            if not verify_shards:
                return folder.resolve()
            try:
                return validate_checkpoint_dir(folder).resolve()
            except FileNotFoundError as exc:
                incomplete_error = exc

        spec = manifest(alias)
        try:
            hub_path = _resolve_hub(
                spec["model_id"],
                revision=revision or spec.get("revision"),
                allow_download=allow_download,
            )
        except FileNotFoundError as exc:
            if incomplete_error is not None:
                raise incomplete_error from exc
            raise FileNotFoundError(
                f"checkpoint for {alias!r} ({spec['model_id']}) not found locally; "
                f"run `magos download {alias}` or set MAGOS_MODEL_DIR"
            ) from exc
        if verify_shards:
            validate_checkpoint_dir(hub_path)
        return hub_path.resolve()

    if _is_repo_id(ref):
        hub_path = _resolve_hub(str(ref), revision=revision, allow_download=allow_download)
        if verify_shards:
            validate_checkpoint_dir(hub_path)
        return hub_path.resolve()

    raise FileNotFoundError(f"unknown model or missing checkpoint directory: {ref}")


resolve_checkpoint = checkpoint


def parse_numerical_gate(config: dict) -> dict:
    """Normalize asset numerical gate keys across dense and hybrid configs."""
    raw = config.get("numerical", config) or {}
    cosine_min = raw.get("cosine_min", raw.get("hf_cosine_diagnostic", 0.999))
    require_top1 = raw.get("require_top1", raw.get("top1_required", False))
    require_finite = raw.get("require_finite", True)
    return dict(
        cosine_min=float(cosine_min),
        require_top1=bool(require_top1),
        require_finite=bool(require_finite),
    )


def inputs(asset: str | os.PathLike, contexts=None) -> dict:
    """Read fixed prompt rows and one decode token per request."""
    path = Path(asset) / "baselines/inputs.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    for context in contexts or cases:
        case = cases[str(context)]
        if not case["tokens"] or len(case["prompts"]) != len(case["tokens"]):
            raise ValueError(f"{path}: incomplete requests at {context}")
        if any(len(row) != int(context) for row in case["prompts"]):
            raise ValueError(f"{path}: wrong prompt length at {context}")
    return cases


class Asset:
    """Resolve an executable backend, plan, checkpoint, and fixed comparison inputs."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).resolve()
        self.config = cfg = yaml.safe_load((self.path / "config.yaml").read_text(encoding="utf-8"))
        self.model, self.hardware, self.batch = cfg["model"], cfg["hardware"], cfg["batch"]
        self.contexts = tuple(cfg.get("contexts", ()))
        self.engines = tuple(cfg.get("benchmark", {}).get("engines", ("megakernel", "mpk", "sglang", "vllm")))
        self.package = f"megakernel_models.{self.model}.hardware.{self.hardware}"
        default = f"{self.package}.batch{self.batch}"
        self.backend = cfg.get("implementation", default).replace("/", ".")

    @property
    def checkpoint(self) -> Path:
        return checkpoint(self.model)

    @cached_property
    def cases(self) -> dict:
        return inputs(self.path, self.contexts)

    def inputs(self, context: int) -> dict:
        if context not in self.contexts:
            raise ValueError(f"unknown context {context}")
        row = self.cases[str(context)]
        if len(row["tokens"]) != self.batch:
            raise ValueError(f"expected {self.batch} requests")
        return row

    @classmethod
    def resolve(cls, asset: "Asset" | str | os.PathLike) -> "Asset":
        return asset if isinstance(asset, cls) else cls(asset)

    def engine_class(self):
        local_runtime()
        return import_module(self.backend + ".engine").MegakernelEngine

    def options(self, **overrides) -> dict:
        cfg = self.config
        options = dict(hardware=self.hardware, plan=self.path / "plan.json", max_seq=cfg["max_seq"])
        for key, value in cfg.get("runtime", {}).items():
            if key in (
                "consumer_warps", "instruction_slots", "page_bytes", "num_pages",
                "scratch_bytes", "instruction_words", "prefetch_depth", "max_dynamic_semaphores",
            ):
                options[key] = value
            elif key == "management_warps":
                options["auxiliary_warps"] = value
        if "prefill_chunk" in cfg:
            options["prefill_chunk"] = cfg["prefill_chunk"]
        return options | overrides

    def load(self, model_path=None, **options):
        return self.engine_class().from_pretrained(model_path or self.model, **self.options(**options))

    def attach(self, model, tokenizer, **options):
        return self.engine_class().from_hf(model, tokenizer, **self.options(**options))


def model_dimensions(model: str):
    """Return the model dimensions shared by scheduler and runtime backends."""
    spec = manifest(model)
    dims = import_module(f"megakernel_models.{model}.config").Dimensions
    if "dims" in spec:
        return dims.from_dict(spec["dims"])
    return dims.from_json(ROOT / spec["source_config"])


@dataclass(frozen=True)
class DenseDims:
    hidden: int
    inter: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    eps: float

    @classmethod
    def from_hf(cls, config) -> "DenseDims":
        return cls(
            hidden=config.hidden_size,
            inter=config.intermediate_size,
            layers=config.num_hidden_layers,
            heads=config.num_attention_heads,
            kv_heads=config.num_key_value_heads,
            head_dim=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
            vocab=config.vocab_size,
            eps=config.rms_norm_eps,
        )

    @classmethod
    def from_dict(cls, data) -> "DenseDims":
        if "hidden" in data:
            return cls(**{name: data[name] for name in cls.__dataclass_fields__})
        from types import SimpleNamespace
        return cls.from_hf(SimpleNamespace(**data))

    @classmethod
    def from_json(cls, path) -> "DenseDims":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def q_dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.q_dim + 2 * self.kv_dim

    @property
    def gqa(self) -> int:
        return self.heads // self.kv_heads

    @property
    def attn_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def down_chunk(self) -> int:
        if self.inter % self.hidden:
            raise ValueError(f"intermediate {self.inter} not a multiple of hidden {self.hidden}")
        return self.hidden

    @property
    def n_down_chunks(self) -> int:
        return self.inter // self.down_chunk
