from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake

from deltavram.cli import main as cli_main
from deltavram.pipeline.config import load_pipeline_config
from deltavram.pipeline.manifest import verify_manifest
from deltavram.pipeline.scorer import _to_pyarrow_table, run_score
from deltavram.pipeline.trainer import run_train


def _make_table(n_rows: int, dim: int, seed: int = 19) -> pa.Table:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_rows, dim)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(dim,)).astype(np.float32)
    y = (x @ w).astype(np.float32)
    return pa.table(
        {
            "id": pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64()),
            "features": pa.FixedSizeListArray.from_arrays(
                pa.array(x.reshape(-1), type=pa.float32()),
                list_size=dim,
            ),
            "label": pa.array(y, type=pa.float32()),
        }
    )


def test_column_mapping_closed_loop_cpu(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Column-mapped Delta tables (delta.columnMapping.mode='name') must work cleanly
    on CPU CI across train -> score -> status --json via DataFusion.
    """
    src = tmp_path / "cm_features_delta"
    dst = tmp_path / "cm_predictions_delta"
    dlq = tmp_path / "cm_dlq_delta"
    art = tmp_path / "artifacts"
    dim = 32

    write_deltalake(
        str(src),
        _make_table(n_rows=128, dim=dim),
        mode="error",
        configuration={"delta.columnMapping.mode": "name"},
    )

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "column_mapping_cpu"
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
  mode: "snapshot"
  batch_size: 64
  commit_every_rows: 128
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    assert cli_main(["train", str(cfg_file)]) == 0
    manifest, _ = verify_manifest(art / "manifest.json")
    assert manifest.source_delta_version == 0

    assert cli_main(["score", str(cfg_file)]) == 0
    preds = _to_pyarrow_table(DeltaTable(str(dst)).to_pyarrow_table(engine="datafusion"))
    assert preds.num_rows == 128
    assert sorted(preds.column("id").to_pylist()) == list(range(128))
    assert set(preds.column("_model_sha256").to_pylist()) == {manifest.model_sha256}

    capsys.readouterr()
    assert cli_main(["status", str(cfg_file), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["manifest_status"] == "verified"
    assert status["source_delta_version"] == 0
    assert status["target_delta_version"] == 0


def test_remote_cloud_uri_propagates_storage_options_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify that abfss:// / s3:// URIs pass data.storage_options through train, score,
    and version checks while routing all I/O to mapped local Delta backing tables.
    """
    local_src = tmp_path / "backing_src"
    local_dst = tmp_path / "backing_dst"
    local_dlq = tmp_path / "backing_dlq"
    art = tmp_path / "artifacts"
    dim = 32

    write_deltalake(str(local_src), _make_table(n_rows=64, dim=dim), mode="error")

    remote_src = "abfss://lake@acct.dfs.core.windows.net/features_delta"
    remote_dst = "abfss://lake@acct.dfs.core.windows.net/predictions_delta"
    remote_dlq = "s3://bucket-name/dlq_delta"
    uri_map = {
        remote_src: str(local_src),
        remote_dst: str(local_dst),
        remote_dlq: str(local_dlq),
    }
    expected_opts = {
        "azure_storage_account_name": "acct",
        "azure_storage_sas_token": "sv=2024-01-01&sig=test",
    }

    observed_calls: list[tuple[str, str, dict[str, str] | None]] = []
    real_delta_table = DeltaTable
    real_write_deltalake = write_deltalake

    def _fake_delta_table(
        table_uri: str,
        version: int | None = None,
        storage_options: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> DeltaTable:
        observed_calls.append(("DeltaTable", str(table_uri), storage_options))
        mapped = uri_map.get(str(table_uri), str(table_uri))
        if version is not None:
            return real_delta_table(mapped, version=version, **kwargs)
        return real_delta_table(mapped, **kwargs)

    def _fake_write_deltalake(
        table_or_uri: str,
        data: Any,
        *,
        mode: str = "error",
        storage_options: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        observed_calls.append(("write_deltalake", str(table_or_uri), storage_options))
        mapped = uri_map.get(str(table_or_uri), str(table_or_uri))
        real_write_deltalake(mapped, data, mode=mode, **kwargs)

    monkeypatch.setattr("deltavram.pipeline.manifest.DeltaTable", _fake_delta_table)
    monkeypatch.setattr("deltavram.pipeline.trainer.DeltaTable", _fake_delta_table)
    monkeypatch.setattr("deltavram.pipeline.scorer.DeltaTable", _fake_delta_table)
    monkeypatch.setattr("deltavram.pipeline.scorer.write_deltalake", _fake_write_deltalake)

    cfg_file = tmp_path / "cloud_pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "cloud_storage_options_test"
artifact_dir: "{art}"
data:
  source_table: "{remote_src}"
  target_table: "{remote_dst}"
  dlq_table: "{remote_dlq}"
  feature_dim: {dim}
  storage_options:
    azure_storage_account_name: "acct"
    azure_storage_sas_token: "sv=2024-01-01&sig=test"
model:
  architecture: "mlp"
  hidden_dim: 64
  output_dim: 1
  compression: "fp16"
train:
  epochs: 1
  batch_size: 32
  device: "cpu"
score:
  mode: "snapshot"
  batch_size: 32
  device: "cpu"
telemetry:
  enabled: true
""",
        encoding="utf-8",
    )

    cfg = load_pipeline_config(cfg_file)
    tr = run_train(cfg)
    assert tr.manifest.source_table == remote_src

    sc = run_score(cfg)
    assert sc.rows_scored == 64
    assert sc.target_table == remote_dst

    # Confirm zero accidental local directories named "abfss:" or "s3:" were created
    assert not (tmp_path / "abfss:").exists()
    assert not (tmp_path / "s3:").exists()

    # Confirm every remote call received the exact configured storage_options
    remote_calls = [c for c in observed_calls if c[1] in uri_map]
    assert len(remote_calls) >= 4
    assert all(opts == expected_opts for _, _, opts in remote_calls)
    assert any(kind == "write_deltalake" and uri == remote_dst for kind, uri, _ in remote_calls)
