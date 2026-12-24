from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import write_deltalake

from deltavram.cli import main as cli_main
from deltavram.pipeline.config import load_pipeline_config
from deltavram.pipeline.manifest import verify_manifest
from deltavram.pipeline.models import load_model_from_manifest
from deltavram.pipeline.trainer import run_train

HAS_CUDA = torch.cuda.is_available()
HAS_SUBBIT = importlib.util.find_spec("subbit") is not None


def _write_synthetic_delta(path: Path, n_rows: int, dim: int, inject_nans: int = 0) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
    true_w = rng.normal(0.0, 0.2, size=(dim,)).astype(np.float32)
    y = (x @ true_w).astype(np.float32)

    if inject_nans > 0:
        x[:inject_nans, 0] = np.nan

    feat_arr = pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1), type=pa.float32()), dim)
    tbl = pa.table(
        {
            "id": pa.array(np.arange(n_rows, dtype=np.int64)),
            "features": feat_arr,
            "label": pa.array(y, type=pa.float32()),
        }
    )
    write_deltalake(str(path), tbl, mode="overwrite")


def test_train_fp16_cpu_skips_nans_writes_verified_manifest_and_telemetry(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    art = tmp_path / "artifacts"
    _write_synthetic_delta(src, n_rows=256, dim=32, inject_nans=2)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "cpu_train_test"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{tmp_path / 'preds_delta'}"
  dlq_table: "{tmp_path / 'dlq_delta'}"
  feature_dim: 32
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: 1
  compression: "fp16"
train:
  epochs: 2
  batch_size: 64
  lr: 0.01
  max_drift_tol: 0.05
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    rc = cli_main(["train", str(cfg_file)])
    assert rc == 0

    manifest, model_path = verify_manifest(art / "manifest.json")
    assert manifest.source_delta_version == 0
    assert manifest.compression == "fp16"
    assert manifest.extra["skipped_rows"] == 4  # 2 NaN rows skipped across 2 epochs
    assert manifest.fp16_vs_packed_mean_abs_diff == pytest.approx(0.0, abs=1e-6)

    reloaded = load_model_from_manifest(manifest, model_path, device="cpu")
    out = reloaded(torch.zeros((4, 32), dtype=torch.float16))
    assert out.shape == (4, 1)
    assert torch.isfinite(out).all()

    tel_lines = (art / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(tel_lines) == 1
    rec = json.loads(tel_lines[0])
    assert rec["mode"] == "train"
    assert rec["rows"] > 0
    assert rec["extra"]["pipeline_name"] == "cpu_train_test"


@pytest.mark.skipif(not (HAS_CUDA and HAS_SUBBIT), reason="Requires CUDA GPU and subbit-runtime")
def test_train_cuda_deltavram_loader_and_subbit_packing(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    art = tmp_path / "artifacts"
    _write_synthetic_delta(src, n_rows=512, dim=64, inject_nans=0)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "gpu_subbit_train_test"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{tmp_path / 'preds_delta'}"
  dlq_table: "{tmp_path / 'dlq_delta'}"
  feature_dim: 64
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: 1
  compression: "subbit"
  rank: 32
train:
  epochs: 2
  batch_size: 128
  lr: 0.01
  max_drift_tol: 0.0
  device: "cuda"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    rc = cli_main(["train", str(cfg_file)])
    assert rc == 0

    manifest, model_path = verify_manifest(art / "manifest.json")
    assert manifest.compression == "subbit"
    assert "fc1" in manifest.extra["compressed_layers"]
    assert manifest.extra["compressed_layers"]["fc1"]["rank"] == 32
    assert manifest.fp16_vs_packed_mean_abs_diff is not None

    reloaded = load_model_from_manifest(manifest, model_path, device="cuda:0")
    from subbit.layers import FactorizedBinaryLinear

    assert isinstance(reloaded.fc1, FactorizedBinaryLinear)
    out = reloaded(torch.randn((8, 64), device="cuda:0", dtype=torch.float16))
    assert out.shape == (8, 1)
    assert torch.isfinite(out).all()



def test_train_fails_when_packed_drift_exceeds_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "features_delta"
    art = tmp_path / "artifacts"
    _write_synthetic_delta(src, n_rows=128, dim=32, inject_nans=0)

    def _noisy_compress(model: torch.nn.Module, *, rank: int, subbit_mode: str = "nanoquant"):
        noisy = model.to(dtype=torch.float16)
        with torch.no_grad():
            noisy.fc2.bias.add_(10.0)
        return noisy, {
            "fc1": {
                "in_features": 32,
                "out_features": 64,
                "rank": rank,
                "mode": subbit_mode,
                "bias": True,
            }
        }

    monkeypatch.setattr("deltavram.pipeline.trainer.compress_model_subbit", _noisy_compress)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "drift_gate_test"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{tmp_path / 'preds_delta'}"
  dlq_table: "{tmp_path / 'dlq_delta'}"
  feature_dim: 32
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: 1
  compression: "subbit"
  rank: 32
train:
  epochs: 1
  batch_size: 64
  lr: 0.01
  max_drift_tol: 0.05
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    cfg = load_pipeline_config(cfg_file)
    with pytest.raises(RuntimeError, match="exceeds train.max_drift_tol"):
        run_train(cfg)

    assert not (art / "manifest.json").exists()
    assert not (art / "model.safetensors").exists()
    assert not (art / "telemetry.jsonl").exists()

