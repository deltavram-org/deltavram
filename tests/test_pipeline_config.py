from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest
from deltalake import write_deltalake

from deltavram.cli import main as cli_main
from deltavram.pipeline.config import ConfigValidationError, load_pipeline_config
from deltavram.pipeline.manifest import (
    ManifestVerificationError,
    ModelManifest,
    compute_file_sha256,
    save_manifest,
    verify_manifest,
)


def test_config_load_defaults_and_cloud_uri_passthrough(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        """
pipeline_name: "cloud_test"
artifact_dir: "./out_artifacts"
data:
  source_table: "s3://bucket/lake/features"
  target_table: "abfss://container@acct.dfs.core.windows.net/preds"
  dlq_table: "./local_dlq"
  feature_dim: 64
""",
        encoding="utf-8",
    )

    cfg = load_pipeline_config(cfg_file)
    assert cfg.pipeline_name == "cloud_test"
    assert cfg.data.source_table == "s3://bucket/lake/features"
    assert cfg.data.target_table == "abfss://container@acct.dfs.core.windows.net/preds"
    assert cfg.data.dlq_table == str((tmp_path / "local_dlq").resolve())
    assert cfg.score.checkpoint_path == str((tmp_path / "out_artifacts" / "checkpoint.json").resolve())
    assert cfg.telemetry.jsonl_path == str((tmp_path / "out_artifacts" / "telemetry.jsonl").resolve())


def test_config_validation_rejects_invalid_fields(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text(
        """
pipeline_name: ""
data:
  source_table: "./src"
  target_table: "./dst"
  feature_dim: 0
model:
  compression: "int3"
score:
  mode: "streaming"
  ring_slots: 1
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigValidationError) as exc_info:
        load_pipeline_config(cfg_file)
    msg = str(exc_info.value)
    assert "pipeline_name" in msg
    assert "feature_dim" in msg
    assert "compression" in msg
    assert "ring_slots" in msg


def test_manifest_verify_and_tamper_detection(tmp_path: Path) -> None:
    weights_path = tmp_path / "model.safetensors"
    weights_path.write_bytes(b"fake-safetensors-payload-v1")

    manifest = ModelManifest(
        pipeline_name="unit_test",
        run_id="run_001",
        source_table="./src",
        source_delta_version=3,
        model_file="model.safetensors",
        model_sha256=compute_file_sha256(weights_path),
        architecture="mlp",
        feature_dim=64,
        hidden_dim=128,
        output_dim=1,
        compression="fp16",
        rank=16,
        train_loss=0.012,
    )
    manifest_path = save_manifest(manifest, tmp_path / "manifest.json")

    loaded, resolved_model = verify_manifest(manifest_path)
    assert loaded.source_delta_version == 3
    assert resolved_model == weights_path.resolve()

    # Tamper with weights and confirm integrity check catches it
    weights_path.write_bytes(b"tampered-payload")
    with pytest.raises(ManifestVerificationError, match="SHA-256 mismatch"):
        verify_manifest(manifest_path)


def test_cli_status_json_reads_delta_version_and_manifest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src_table = tmp_path / "source_delta"
    write_deltalake(
        str(src_table),
        pa.table({"id": [1, 2], "features": [[0.1, 0.2], [0.3, 0.4]], "label": [1.0, 0.0]}),
    )

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    weights = art_dir / "model.safetensors"
    weights.write_bytes(b"weights-bytes")

    save_manifest(
        ModelManifest(
            pipeline_name="cli_status_test",
            run_id="run_42",
            source_table=str(src_table),
            source_delta_version=0,
            model_file="model.safetensors",
            model_sha256=compute_file_sha256(weights),
            architecture="mlp",
            feature_dim=2,
            hidden_dim=8,
            output_dim=1,
            compression="fp16",
            rank=4,
            train_loss=0.05,
        ),
        art_dir / "manifest.json",
    )

    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        f"""
pipeline_name: "cli_status_test"
artifact_dir: "{art_dir}"
data:
  source_table: "{src_table}"
  target_table: "{tmp_path / 'target_delta'}"
  dlq_table: "{tmp_path / 'dlq_delta'}"
  feature_dim: 2
""",
        encoding="utf-8",
    )

    exit_code = cli_main(["status", str(cfg_file), "--json"])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["source_delta_version"] == 0
    assert payload["target_delta_version"] is None
    assert payload["manifest_status"] == "verified"
    assert payload["manifest"]["run_id"] == "run_42"
