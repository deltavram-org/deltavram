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
from deltavram.pipeline.manifest import verify_manifest
from deltavram.pipeline.scorer import _to_pyarrow_table

HAS_CUDA = torch.cuda.is_available()
HAS_SUBBIT = importlib.util.find_spec("subbit") is not None


def _make_dv_feature_table(n_rows: int, dim: int, seed: int = 21) -> pa.Table:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
    w = rng.normal(0.0, 0.2, size=(dim,)).astype(np.float32)
    y = (x @ w).astype(np.float32)
    feat_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(x.reshape(-1), type=pa.float32()),
        list_size=dim,
    )
    return pa.table(
        {
            "id": pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64()),
            "features": feat_arr,
            "label": pa.array(y, type=pa.float32()),
        }
    )


@pytest.mark.parametrize(
    ("device", "compression"),
    [
        ("cpu", "fp16"),
        pytest.param(
            "cuda",
            "subbit",
            marks=pytest.mark.skipif(
                not (HAS_CUDA and HAS_SUBBIT),
                reason="Requires CUDA GPU and subbit-runtime",
            ),
        ),
    ],
)
def test_e2e_deletion_vectors_closed_loop_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    device: str,
    compression: str,
) -> None:
    """
    End-to-end closed loop over a Delta table with Deletion Vectors enabled:
      v0 write (192 rows) -> v1 logical DELETE (id < 32)
      -> deltavram train -> deltavram score -> deltavram status --json.
    """
    src = tmp_path / "dv_features_delta"
    dst = tmp_path / "dv_predictions_delta"
    dlq = tmp_path / "dv_dlq_delta"
    art = tmp_path / "artifacts"
    dim = 64

    write_deltalake(
        str(src),
        _make_dv_feature_table(n_rows=192, dim=dim),
        mode="error",
        configuration={"delta.enableDeletionVectors": "true"},
    )
    # Logically delete 32 rows via Deletion Vector (table moves to v1)
    DeltaTable(str(src)).delete("id < 32")

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "dv_closed_loop_{device}"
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
  compression: "{compression}"
  rank: 32
train:
  epochs: 2
  batch_size: 64
  lr: 0.01
  max_drift_tol: 0.0
  device: "{device}"
score:
  mode: "snapshot"
  batch_size: 64
  ring_slots: 3
  commit_every_rows: 100
  quarantine_non_finite: true
  device: "{device}"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    # 1. Train against v1 (must exclude logically deleted rows)
    assert cli_main(["train", str(cfg_file)]) == 0
    manifest, _ = verify_manifest(art / "manifest.json")
    assert manifest.source_delta_version == 1
    assert manifest.compression == compression

    # 2. Score against v1 (must exclude logically deleted rows and stamp lineage)
    assert cli_main(["score", str(cfg_file)]) == 0
    preds = _to_pyarrow_table(DeltaTable(str(dst)).to_pyarrow_table(engine="datafusion"))
    assert preds.num_rows == 160
    pred_ids = sorted(preds.column("id").to_pylist())
    assert pred_ids[0] == 32
    assert pred_ids[-1] == 191
    assert set(preds.column("_source_delta_version").to_pylist()) == {1}
    assert set(preds.column("_model_sha256").to_pylist()) == {manifest.model_sha256}

    # 3. Clear stdout from train/score, then verify `deltavram status --json`
    capsys.readouterr()
    assert cli_main(["status", str(cfg_file), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["source_delta_version"] == 1
    assert status["target_delta_version"] == 1  # v0 initial write (100 rows) + v1 MERGE (60 rows)
    assert status["manifest_status"] == "verified"
    assert status["telemetry_records"] == 2

    # 4. Verify emitted JSONL telemetry schema
    records = [
        json.loads(line)
        for line in (art / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    assert [r["mode"] for r in records] == ["train", "score_snapshot"]
    for rec in records:
        assert rec["record_type"] == "deltavram_stream_run"
        assert rec["rows"] > 0
        assert rec["wall_ms"] > 0
        assert rec["extra"]["pipeline_name"] == f"dv_closed_loop_{device}"


HAS_SUBBIT_DATABRICKS = (
    importlib.util.find_spec("subbit_databricks") is not None
    and importlib.util.find_spec("pyspark") is not None
)


@pytest.mark.skipif(
    not HAS_SUBBIT_DATABRICKS,
    reason="Requires subbit-databricks and pyspark installed in active environment",
)
def test_e2e_three_repo_telemetry_bridge_to_subbit_databricks(tmp_path: Path) -> None:
    """
    Full 3-repo closed loop:
      1. deltavram train (+ subbit-runtime compression when CUDA is available)
      2. deltavram score (snapshot bootstrap + incremental CDF with NaN DLQ quarantine)
      3. subbit-databricks Medallion ETL ingesting emitted JSONL into Bronze/Silver/Gold Delta tables.
    """
    from subbit_databricks.medallion_etl import create_local_delta_spark, run_medallion_pipeline

    use_gpu = HAS_CUDA and HAS_SUBBIT
    device = "cuda" if use_gpu else "cpu"
    compression = "subbit" if use_gpu else "fp16"

    src = tmp_path / "features_delta"
    dst = tmp_path / "predictions_delta"
    dlq = tmp_path / "dlq_delta"
    art = tmp_path / "artifacts"
    bronze_root = tmp_path / "bronze_telemetry"
    telemetry_jsonl = bronze_root / "deltavram_stream_runs" / "runs.jsonl"
    lakehouse_root = tmp_path / "lakehouse"
    dim = 64

    write_deltalake(
        str(src),
        _make_dv_feature_table(n_rows=128, dim=dim, seed=31),
        mode="error",
        configuration={"delta.enableChangeDataFeed": "true"},
    )

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "three_repo_e2e"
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
  compression: "{compression}"
  rank: 32
train:
  epochs: 2
  batch_size: 64
  lr: 0.01
  max_drift_tol: 0.0
  device: "{device}"
score:
  mode: "cdf"
  batch_size: 64
  ring_slots: 3
  commit_every_rows: 64
  quarantine_non_finite: true
  device: "{device}"
telemetry:
  jsonl_path: "{telemetry_jsonl}"
  enabled: true
""",
        encoding="utf-8",
    )

    # 1. Train + 2. Snapshot bootstrap score
    assert cli_main(["train", str(cfg_file)]) == 0
    assert cli_main(["score", str(cfg_file)]) == 0

    # 3. Append 16 valid rows + 2 NaN rows and score incrementally via CDF
    rng = np.random.default_rng(77)
    x_new = rng.normal(0.0, 1.0, size=(18, dim)).astype(np.float32)
    x_new[16, 0] = np.nan
    x_new[17, 2] = np.inf
    y_new = np.zeros(18, dtype=np.float32)
    append_tbl = pa.table(
        {
            "id": pa.array(np.arange(128, 146, dtype=np.int64), type=pa.int64()),
            "features": pa.FixedSizeListArray.from_arrays(
                pa.array(x_new.reshape(-1), type=pa.float32()),
                list_size=dim,
            ),
            "label": pa.array(y_new, type=pa.float32()),
        }
    )
    write_deltalake(str(src), append_tbl, mode="append")
    assert cli_main(["score", str(cfg_file)]) == 0

    # 4. Ingest JSONL telemetry into subbit-databricks Bronze/Silver/Gold Medallion tables
    spark = create_local_delta_spark(app_name="deltavram-three-repo-e2e", threads=2)
    try:
        counts = run_medallion_pipeline(
            spark=spark,
            mode="local",
            bronze_root=bronze_root,
            lakehouse_root=lakehouse_root,
        )
        assert counts["silver_deltavram_stream_runs"] == 3
        assert counts["gold_deltavram_run_summary"] == 3

        silver_rows = (
            spark.read.format("delta")
            .load(str(lakehouse_root / "silver" / "deltavram_stream_runs"))
            .collect()
        )
        by_mode = {row["mode"]: row for row in silver_rows}
        assert set(by_mode.keys()) == {"train", "score_snapshot", "score_cdf"}
        assert by_mode["score_cdf"]["pipeline_name"] == "three_repo_e2e"
        assert by_mode["score_cdf"]["rows"] == 16
        assert by_mode["score_cdf"]["skipped_rows"] == 2
        assert by_mode["score_cdf"]["compression"] == compression
        assert by_mode["score_cdf"]["quarantine_rate_pct"] == pytest.approx(11.1111, abs=1e-3)

        gold_rows = (
            spark.read.format("delta")
            .load(str(lakehouse_root / "gold" / "deltavram_run_summary"))
            .collect()
        )

        gold_by_mode = {row["mode"]: row for row in gold_rows}
        assert gold_by_mode["score_snapshot"]["total_rows"] == 128
        assert gold_by_mode["score_cdf"]["total_skipped_rows"] == 2
        assert gold_by_mode["score_cdf"]["avg_rows_per_sec"] > 0.0
    finally:
        spark.stop()
