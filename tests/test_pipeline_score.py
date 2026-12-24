from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import DeltaTable, write_deltalake

from deltavram.cli import main as cli_main
from deltavram.pipeline.config import load_pipeline_config
from deltavram.pipeline.manifest import verify_manifest
from deltavram.pipeline.scorer import _to_pyarrow_table, run_score

HAS_CUDA = torch.cuda.is_available()
HAS_SUBBIT = importlib.util.find_spec("subbit") is not None


def _read_table(path: Path) -> pa.Table:
    return _to_pyarrow_table(DeltaTable(str(path)).to_pyarrow_table(engine="datafusion"))


def _make_feature_table(
    ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> pa.Table:
    dim = x.shape[1]
    feat_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(x.astype(np.float32).reshape(-1), type=pa.float32()),
        dim,
    )
    return pa.table(
        {
            "id": pa.array(ids.astype(np.int64), type=pa.int64()),
            "features": feat_arr,
            "label": pa.array(y.astype(np.float32), type=pa.float32()),
        }
    )


def _init_cdf_delta(path: Path, n_rows: int, dim: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
    true_w = rng.normal(0.0, 0.2, size=(dim,)).astype(np.float32)
    y = (x @ true_w).astype(np.float32)
    tbl = _make_feature_table(np.arange(n_rows, dtype=np.int64), x, y)
    write_deltalake(
        str(path),
        tbl,
        mode="overwrite",
        configuration={"delta.enableChangeDataFeed": "true"},
    )
    return true_w


def test_score_cpu_bootstrap_cdf_quarantine_and_lineage(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    dlq = tmp_path / "dlq_delta"
    art = tmp_path / "artifacts"
    dim = 32
    true_w = _init_cdf_delta(src, n_rows=128, dim=dim)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "cpu_cdf_scoring"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{dst}"
  dlq_table: "{dlq}"
  feature_dim: {dim}
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: 1
  compression: "fp16"
train:
  epochs: 2
  batch_size: 64
  lr: 0.01
  device: "cpu"
score:
  mode: "cdf"
  batch_size: 32
  commit_every_rows: 50
  quarantine_non_finite: true
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    # 1. Train & verify manifest
    assert cli_main(["train", str(cfg_file)]) == 0
    manifest, _ = verify_manifest(art / "manifest.json")

    # 2. First score run auto-bootstraps from snapshot v0
    assert cli_main(["score", str(cfg_file)]) == 0
    pred_v0 = _read_table(dst)
    assert pred_v0.num_rows == 128
    assert set(pred_v0.column("_source_delta_version").to_pylist()) == {0}
    assert set(pred_v0.column("_model_sha256").to_pylist()) == {manifest.model_sha256}
    assert not (dlq / "_delta_log").exists()

    # 3. Immediate re-run with no new commits is a clean no-op
    assert cli_main(["score", str(cfg_file)]) == 0
    assert _read_table(dst).num_rows == 128

    # 4. Append v1 with 30 valid rows + 3 corrupted rows (NaN, +Inf, -Inf)
    rng = np.random.default_rng(99)
    new_x = rng.normal(0.0, 1.0, size=(33, dim)).astype(np.float32)
    new_y = (new_x @ true_w).astype(np.float32)
    new_x[30, 0] = np.nan
    new_x[31, 3] = np.inf
    new_x[32, 5] = -np.inf
    new_ids = np.arange(128, 161, dtype=np.int64)
    write_deltalake(str(src), _make_feature_table(new_ids, new_x, new_y), mode="append")

    # 5. Update 5 existing rows in v2 via Delta MERGE
    upd_ids = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    upd_x = rng.normal(0.5, 1.0, size=(5, dim)).astype(np.float32)
    upd_y = (upd_x @ true_w).astype(np.float32)
    (
        DeltaTable(str(src))
        .merge(
            source=_make_feature_table(upd_ids, upd_x, upd_y),
            predicate="t.id = s.id",
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .execute()
    )

    # 6. Incremental CDF score covers v1..v2
    assert cli_main(["score", str(cfg_file)]) == 0

    pred_final = _read_table(dst)
    ids_list = pred_final.column("id").to_pylist()
    assert pred_final.num_rows == 158  # 128 + 30 valid new rows, zero duplicates
    assert len(set(ids_list)) == 158

    ver_by_id = dict(zip(ids_list, pred_final.column("_source_delta_version").to_pylist(), strict=True))
    for uid in [0, 1, 2, 3, 4, 128, 157]:
        assert ver_by_id[uid] == 2
    assert ver_by_id[10] == 0  # Untouched row keeps original bootstrap version

    # 7. Verify quarantined DLQ rows & lineage
    dlq_tbl = _read_table(dlq)
    assert dlq_tbl.num_rows == 3
    assert sorted(dlq_tbl.column("id").to_pylist()) == [158, 159, 160]
    assert set(dlq_tbl.column("reason").to_pylist()) == {"non_finite_features"}
    assert set(dlq_tbl.column("_model_sha256").to_pylist()) == {manifest.model_sha256}

    # 8. Verify telemetry JSONL captured all 4 runs (train, bootstrap, noop, incremental cdf)
    records = [
        json.loads(line)
        for line in (art / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    assert [r["mode"] for r in records] == ["train", "score_snapshot", "score_noop", "score_cdf"]
    assert records[-1]["extra"]["quarantined_rows"] == 3


def test_score_rejects_tampered_model_artifact(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    art = tmp_path / "artifacts"
    _init_cdf_delta(src, n_rows=64, dim=32)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "tamper_test"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{dst}"
  dlq_table: "{tmp_path / 'dlq_delta'}"
  feature_dim: 32
train:
  epochs: 1
  batch_size: 32
  device: "cpu"
score:
  mode: "snapshot"
  device: "cpu"
""",
        encoding="utf-8",
    )

    assert cli_main(["train", str(cfg_file)]) == 0
    # Tamper with model weights on disk
    (art / "model.safetensors").write_bytes(b"corrupted-weights")

    rc = cli_main(["score", str(cfg_file)])
    assert rc == 2
    assert not (dst / "_delta_log").exists()


@pytest.mark.skipif(not (HAS_CUDA and HAS_SUBBIT), reason="Requires CUDA GPU and subbit-runtime")
def test_score_cuda_ring_buffer_subbit_cdf_e2e(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    dlq = tmp_path / "dlq_delta"
    art = tmp_path / "artifacts"
    dim = 64
    true_w = _init_cdf_delta(src, n_rows=512, dim=dim)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "gpu_subbit_closed_loop"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{dst}"
  dlq_table: "{dlq}"
  feature_dim: {dim}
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
score:
  mode: "cdf"
  batch_size: 128
  ring_slots: 3
  commit_every_rows: 256
  quarantine_non_finite: true
  device: "cuda"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    # Train + pack subbit weights on GPU
    assert cli_main(["train", str(cfg_file)]) == 0

    # Bootstrap snapshot scoring via triple-buffered PinnedVRAMRingBuffer
    assert cli_main(["score", str(cfg_file)]) == 0
    assert _read_table(dst).num_rows == 512

    # Append 64 valid + 2 NaN rows in v1 and score incrementally via CDF
    rng = np.random.default_rng(123)
    x_new = rng.normal(0.0, 1.0, size=(66, dim)).astype(np.float32)
    y_new = (x_new @ true_w).astype(np.float32)
    x_new[64, 0] = np.nan
    x_new[65, 1] = np.inf
    write_deltalake(
        str(src),
        _make_feature_table(np.arange(512, 578, dtype=np.int64), x_new, y_new),
        mode="append",
    )

    assert cli_main(["score", str(cfg_file)]) == 0
    assert _read_table(dst).num_rows == 576
    assert _read_table(dlq).num_rows == 2

    tel = [
        json.loads(line)
        for line in (art / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    assert tel[-1]["read_engine"] == "deltavram_ring_buffer"
    assert tel[-1]["peak_vram_mb"] > 0.0


def test_score_raises_on_non_finite_when_quarantine_disabled(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    dlq = tmp_path / "dlq_delta"
    art = tmp_path / "artifacts"
    dim = 32
    _init_cdf_delta(src, n_rows=64, dim=dim)

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "strict_no_quarantine"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{dst}"
  dlq_table: "{dlq}"
  feature_dim: {dim}
train:
  epochs: 1
  batch_size: 32
  device: "cpu"
score:
  mode: "snapshot"
  batch_size: 32
  quarantine_non_finite: false
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    assert cli_main(["train", str(cfg_file)]) == 0

    bad_x = np.zeros((1, dim), dtype=np.float32)
    bad_x[0, 0] = np.nan
    bad_y = np.zeros(1, dtype=np.float32)
    write_deltalake(
        str(src),
        _make_feature_table(np.array([64], dtype=np.int64), bad_x, bad_y),
        mode="append",
    )

    cfg = load_pipeline_config(cfg_file)
    with pytest.raises(ValueError, match="quarantine_non_finite=false"):
        run_score(cfg)

    assert not (dlq / "_delta_log").exists()


def test_score_multidim_output_writes_vector_predictions(tmp_path: Path) -> None:
    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    dlq = tmp_path / "dlq_delta"
    art = tmp_path / "artifacts"
    n_rows, dim, out_dim = 64, 32, 4

    rng = np.random.default_rng(55)
    x = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
    w = rng.normal(0.0, 0.2, size=(dim, out_dim)).astype(np.float32)
    y = (x @ w).astype(np.float32)

    tbl = pa.table(
        {
            "id": pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64()),
            "features": pa.FixedSizeListArray.from_arrays(
                pa.array(x.reshape(-1), type=pa.float32()),
                list_size=dim,
            ),
            "label": pa.FixedSizeListArray.from_arrays(
                pa.array(y.reshape(-1), type=pa.float32()),
                list_size=out_dim,
            ),
        }
    )
    write_deltalake(str(src), tbl, mode="error")

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "multidim_output_test"
artifact_dir: "{art}"
data:
  source_table: "{src}"
  target_table: "{dst}"
  dlq_table: "{dlq}"
  feature_dim: {dim}
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: {out_dim}
  compression: "fp16"
train:
  epochs: 2
  batch_size: 32
  lr: 0.01
  device: "cpu"
score:
  mode: "snapshot"
  batch_size: 32
  score_col: "embedding"
  device: "cpu"
""",
        encoding="utf-8",
    )

    assert cli_main(["train", str(cfg_file)]) == 0
    assert cli_main(["score", str(cfg_file)]) == 0

    preds = _read_table(dst)
    assert preds.num_rows == n_rows
    vectors = preds.column("embedding").to_pylist()
    assert len(vectors) == n_rows
    assert all(len(v) == out_dim and all(np.isfinite(val) for val in v) for v in vectors)
