"""Core CPU invariants for ModelSpec, checkpoints, metrics, Asset, and CLI dispatch."""
from __future__ import annotations

import json
import struct
import sys
from types import SimpleNamespace
import pytest

from megakernel_models import Asset, ModelSpec, __main__ as cli_mod, resolve_checkpoint
from megakernel_models.config import parse_numerical_gate, validate_checkpoint_dir
from megakernel_models.metrics import aggregate_stats, mbu, reference_logits, relative_score, useful_bytes


def _fake_safetensors(path, names):
    raw = json.dumps({n: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]} for n in names}).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00")


def test_model_spec_dense_hybrid_and_safetensors(tmp_path):
    dense = dict(model_type="custom_lm", hidden_size=1024, intermediate_size=2048, num_hidden_layers=2,
                 num_attention_heads=8, num_key_value_heads=2, head_dim=128, vocab_size=4096, eos_token_id=[2, 3])
    spec = ModelSpec.from_dict(dense)
    assert not spec.is_hybrid and not spec.qk_norm and spec.gqa == 4 and spec.eos_token_ids == (2, 3)
    (ckpt := tmp_path / "ckpt").mkdir()
    (ckpt / "config.json").write_text(json.dumps(dense))
    _fake_safetensors(ckpt / "model.safetensors", ["model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"])
    assert ModelSpec.from_checkpoint(ckpt).qk_norm is True
    hspec = ModelSpec.from_dict(dict(vision_config={}, text_config=dict(
        model_type="qwen3_5_text", hidden_size=512, intermediate_size=1024, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128, vocab_size=1024, attn_output_gate=True,
        partial_rotary_factor=0.5, layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
    )))
    assert hspec.is_hybrid and hspec.is_multimodal and hspec.norm_style == "plus_one" and hspec.rotary_dim == 64
    assert len(hspec.full_layers) == 1 and len(hspec.linear_layers) == 3
    assert hspec.logical_decode_bytes(64, batch=2, include_state=True) > hspec.logical_decode_bytes(64, batch=2)


def test_checkpoint_validation_and_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv("MAGOS_MODEL_DIR", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    (ckpt := tmp_path / "partial").mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.layers.0.weight": "text.safetensors", "model.visual.w": "vis.safetensors"}}
    ))
    with pytest.raises(FileNotFoundError, match="missing 1 shard"):
        validate_checkpoint_dir(ckpt, text_only=True)
    _fake_safetensors(ckpt / "text.safetensors", ["model.layers.0.weight"])
    assert validate_checkpoint_dir(ckpt, text_only=True) == ckpt
    with pytest.raises(FileNotFoundError, match="missing 1 shard"):
        validate_checkpoint_dir(ckpt, text_only=False)
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        snapshot_download=lambda repo, **kw: (calls.append((repo, kw)), str(ckpt))[1]
    ))
    assert resolve_checkpoint("acme/demo") == ckpt.resolve()
    assert calls == [("acme/demo", {"revision": None, "local_files_only": True})]


def test_metrics_and_numerical_gate(tmp_path):
    assert parse_numerical_gate({"numerical": {"top1_required": True, "hf_cosine_diagnostic": 0.998}}) == {
        "cosine_min": 0.998, "require_top1": True, "require_finite": True,
    }
    acc = {"weight_bytes": 1000, "kv_bytes_per_token": 10, "embedding_bytes_per_request": 50}
    assert useful_bytes(acc, context=20, batch=2) == 1500
    assert mbu(acc, context=20, elapsed_us=1.5, bandwidth_gbps=1.0, batch=2) == pytest.approx(1.0)
    assert relative_score([{"candidate_gpu_decode_us": 2, "baseline_gpu_decode_us": 4},
                           {"candidate_gpu_decode_us": 4, "baseline_gpu_decode_us": 2}]) == pytest.approx(1.0)
    assert aggregate_stats([
        {"finite": True, "top1_match": True, "cosine": 0.999, "max_abs": 0.1, "rmse": 0.01},
        {"finite": True, "top1_match": False, "cosine": 0.990, "max_abs": 0.4, "rmse": 0.05},
    ]) == {"finite": True, "top1_match": False, "cosine": 0.990, "max_abs": 0.4, "rmse": 0.05}
    with pytest.raises(FileNotFoundError, match="hf_reference.pt.gz"):
        reference_logits(tmp_path)


def test_asset_options_and_cli_dispatch(tmp_path, monkeypatch, capsys):
    (tmp_path / "config.yaml").write_text(json.dumps({
        "model": "tiny", "hardware": "h100", "batch": 1, "max_seq": 512, "contexts": [4],
        "runtime": {"consumer_warps": 8, "management_warps": 4, "page_bytes": 4096},
    }))
    (tmp_path / "baselines").mkdir()
    (tmp_path / "baselines/inputs.json").write_text(json.dumps({"4": {"prompts": [[1, 2, 3, 4]], "tokens": [5]}}))
    asset = Asset(tmp_path)
    assert asset.options(max_seq=256)["auxiliary_warps"] == 4 and asset.inputs(4)["tokens"] == [5]
    with pytest.raises(ValueError, match="unknown context"):
        asset.inputs(16)
    monkeypatch.setattr(cli_mod, "download", lambda model, **kw: tmp_path / model)
    cli_mod.main(["download", "acme/demo"])
    assert capsys.readouterr().out.strip() == str(tmp_path / "acme/demo")
    seen = []
    monkeypatch.setattr("agent.__main__.main", seen.append)
    cli_mod.main(["schedule", "--asset", str(tmp_path), "--check-only"])
    assert seen == [["schedule", "--asset", str(tmp_path), "--check-only"]]
