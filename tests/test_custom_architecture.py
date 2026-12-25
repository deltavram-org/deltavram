from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
import torch.nn as nn
from deltalake import DeltaTable, write_deltalake

from deltavram.pipeline.config import (
    DataConfig,
    ModelConfig,
    PipelineConfig,
    ScoreConfig,
    TelemetryConfig,
    TrainConfig,
)
from deltavram.pipeline.manifest import verify_manifest
from deltavram.pipeline.models import _set_submodule, build_model
from deltavram.pipeline.scorer import run_score
from deltavram.pipeline.trainer import run_train

EXAMPLES_RESNET_DIR = Path(__file__).resolve().parent.parent / "examples" / "custom_resnet"
HAS_CUDA = torch.cuda.is_available()
HAS_SUBBIT = importlib.util.find_spec("subbit") is not None


def _make_delta_table(ids: np.ndarray, features: np.ndarray, labels: np.ndarray) -> pa.Table:
    flat = pa.array(features.astype(np.float32).reshape(-1), type=pa.float32())
    feat_arr = pa.FixedSizeListArray.from_arrays(flat, features.shape[1])
    return pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "features": feat_arr,
            "label": pa.array(labels.astype(np.float32), type=pa.float32()),
        }
    )


def _run_custom_resnet_closed_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    device: str,
    compression: str,
) -> tuple[int, int, dict]:
    monkeypatch.syspath_prepend(str(EXAMPLES_RESNET_DIR))
    rng = np.random.default_rng(7)
    feature_dim, n_init, n_cdf, n_bad = 64, 128, 16, 2
    weights = rng.normal(0.0, 0.2, size=(feature_dim,)).astype(np.float32)

    source_table = str(tmp_path / "features_delta")
    target_table = str(tmp_path / "predictions_delta")
    dlq_table = str(tmp_path / "predictions_dlq_delta")
    artifact_dir = tmp_path / "artifacts"

    x_init = rng.normal(0.0, 1.0, size=(n_init, feature_dim)).astype(np.float32)
    y_init = (x_init @ weights).astype(np.float32)
    write_deltalake(
        source_table,
        _make_delta_table(np.arange(n_init, dtype=np.int64), x_init, y_init),
        mode="overwrite",
        configuration={"delta.enableChangeDataFeed": "true"},
    )

    cfg = PipelineConfig(
        pipeline_name=f"test_resnet_{device}_{compression}",
        artifact_dir=artifact_dir,
        data=DataConfig(
            source_table=source_table,
            target_table=target_table,
            dlq_table=dlq_table,
            feature_dim=feature_dim,
        ),
        model=ModelConfig(
            architecture="resnet_model:build_tabular_resnet",
            hidden_dim=64,
            output_dim=1,
            compression=compression,
            rank=8,
        ),
        train=TrainConfig(
            epochs=2,
            batch_size=32,
            lr=1e-3,
            max_drift_tol=5.0 if compression == "subbit" else 0.05,
            device=device,
        ),
        score=ScoreConfig(
            mode="cdf",
            batch_size=64,
            ring_slots=2,
            commit_every_rows=128,
            checkpoint_path=str(artifact_dir / "checkpoint.json"),
            quarantine_non_finite=True,
            device=device,
        ),
        telemetry=TelemetryConfig(jsonl_path=str(artifact_dir / "telemetry.jsonl"), enabled=False),
    )
    cfg.validate()

    run_train(cfg)
    manifest, _ = verify_manifest(cfg.manifest_path)
    assert manifest.architecture == "resnet_model:build_tabular_resnet"

    run_score(cfg)
    assert DeltaTable(target_table).to_pyarrow_table(engine="datafusion").num_rows == n_init

    x_cdf = rng.normal(0.0, 1.0, size=(n_cdf, feature_dim)).astype(np.float32)
    y_cdf = (x_cdf @ weights).astype(np.float32)
    x_cdf[:n_bad, 0] = np.nan
    write_deltalake(
        source_table,
        _make_delta_table(np.arange(n_init, n_init + n_cdf, dtype=np.int64), x_cdf, y_cdf),
        mode="append",
    )

    run_score(cfg)
    return (
        DeltaTable(target_table).to_pyarrow_table(engine="datafusion").num_rows,
        DeltaTable(dlq_table).to_pyarrow_table(engine="datafusion").num_rows,
        manifest.extra,
    )


def test_set_submodule_supports_sequential_and_modulelist() -> None:
    model = nn.Sequential(nn.Linear(8, 8), nn.ModuleList([nn.Linear(8, 4)]))
    r0, r1 = nn.Identity(), nn.Identity()
    _set_submodule(model, "0", r0)
    _set_submodule(model, "1.0", r1)
    assert model[0] is r0 and model[1][0] is r1


def test_build_model_rejects_invalid_architecture_string() -> None:
    with pytest.raises(ValueError, match="Unsupported model.architecture"):
        build_model(ModelConfig(architecture="not_a_factory_path"), feature_dim=32)


def test_custom_resnet_pipeline_cpu_fp16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pred_rows, dlq_rows, _ = _run_custom_resnet_closed_loop(
        tmp_path, monkeypatch, device="cpu", compression="fp16"
    )
    assert (pred_rows, dlq_rows) == (142, 2)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")
def test_custom_resnet_pipeline_cuda_fp16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pred_rows, dlq_rows, _ = _run_custom_resnet_closed_loop(
        tmp_path, monkeypatch, device="cuda", compression="fp16"
    )
    assert (pred_rows, dlq_rows) == (142, 2)


@pytest.mark.skipif(not (HAS_CUDA and HAS_SUBBIT), reason="CUDA GPU and subbit-runtime required")
def test_custom_resnet_pipeline_cuda_subbit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pred_rows, dlq_rows, extra = _run_custom_resnet_closed_loop(
        tmp_path, monkeypatch, device="cuda", compression="subbit"
    )
    assert (pred_rows, dlq_rows) == (142, 2)
    assert set(extra.get("compressed_layers", {}).keys()) == {
        "in_proj",
        "blocks.0.fc1",
        "blocks.0.fc2",
        "blocks.1.fc1",
        "blocks.1.fc2",
    }
