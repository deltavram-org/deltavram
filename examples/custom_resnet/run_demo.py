from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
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
from deltavram.pipeline.scorer import run_score
from deltavram.pipeline.trainer import run_train


def _make_delta_batch(ids: np.ndarray, features: np.ndarray, labels: np.ndarray) -> pa.Table:
    flat = pa.array(features.astype(np.float32).reshape(-1), type=pa.float32())
    feat_arr = pa.FixedSizeListArray.from_arrays(flat, features.shape[1])
    return pa.table(
        {
            "id": pa.array(ids, type=pa.int64()),
            "features": feat_arr,
            "label": pa.array(labels.astype(np.float32), type=pa.float32()),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TabularResNet custom-model closed loop.")
    parser.add_argument("--compression", choices=["fp16", "subbit"], default="fp16")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cdf-rows", type=int, default=256)
    args = parser.parse_args()

    example_dir = Path(__file__).resolve().parent
    if str(example_dir) not in sys.path:
        sys.path.insert(0, str(example_dir))

    rng = np.random.default_rng(42)
    feature_dim = 128
    weights = rng.normal(0.0, 0.25, size=(feature_dim,)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="deltavram_resnet_") as tmp:
        root = Path(tmp)
        source_table = str(root / "features_delta")
        target_table = str(root / "predictions_delta")
        dlq_table = str(root / "predictions_dlq_delta")
        artifact_dir = root / "artifacts"

        x_init = rng.normal(0.0, 1.0, size=(args.rows, feature_dim)).astype(np.float32)
        y_init = (x_init @ weights + 0.1 * np.sin(x_init[:, 0])).astype(np.float32)
        write_deltalake(
            source_table,
            _make_delta_batch(np.arange(args.rows, dtype=np.int64), x_init, y_init),
            mode="overwrite",
            configuration={"delta.enableChangeDataFeed": "true"},
        )

        cfg = PipelineConfig(
            pipeline_name="custom_tabular_resnet",
            artifact_dir=artifact_dir,
            data=DataConfig(
                source_table=source_table,
                target_table=target_table,
                dlq_table=dlq_table,
                feature_dim=feature_dim,
            ),
            model=ModelConfig(
                architecture="resnet_model:build_tabular_resnet",
                hidden_dim=256,
                output_dim=1,
                compression=args.compression,
                rank=16,
            ),
            train=TrainConfig(
                epochs=3,
                batch_size=256,
                lr=1e-3,
                max_drift_tol=2.0 if args.compression == "subbit" else 0.05,
                device=args.device,
            ),
            score=ScoreConfig(
                mode="cdf",
                batch_size=512,
                ring_slots=3,
                commit_every_rows=1024,
                checkpoint_path=str(artifact_dir / "checkpoint.json"),
                quarantine_non_finite=True,
                device=args.device,
            ),
            telemetry=TelemetryConfig(
                jsonl_path=str(artifact_dir / "telemetry.jsonl"),
                enabled=True,
            ),
        )
        cfg.validate()

        train_res = run_train(cfg)
        manifest, model_path = verify_manifest(cfg.manifest_path)
        print("TRAIN:", dataclasses.asdict(train_res))
        print(
            f"MANIFEST VERIFIED: arch={manifest.architecture} "
            f"compression={manifest.compression} "
            f"size_kb={model_path.stat().st_size / 1024:.2f} "
            f"compressed_layers={list(manifest.extra.get('compressed_layers', {}).keys())}"
        )

        score_v0 = run_score(cfg)
        print("SCORE v0 (bootstrap):", dataclasses.asdict(score_v0))

        x_cdf = rng.normal(0.0, 1.0, size=(args.cdf_rows, feature_dim)).astype(np.float32)
        y_cdf = (x_cdf @ weights + 0.1 * np.sin(x_cdf[:, 0])).astype(np.float32)
        x_cdf[:4, 0] = np.nan
        cdf_ids = np.arange(args.rows, args.rows + args.cdf_rows, dtype=np.int64)
        write_deltalake(source_table, _make_delta_batch(cdf_ids, x_cdf, y_cdf), mode="append")

        score_v1 = run_score(cfg)
        print("SCORE v1 (incremental CDF):", dataclasses.asdict(score_v1))

        pred_rows = DeltaTable(target_table).to_pyarrow_table(engine="datafusion").num_rows
        dlq_rows = DeltaTable(dlq_table).to_pyarrow_table(engine="datafusion").num_rows
        print(f"FINAL DELTA STATE: predictions={pred_rows} rows, dlq={dlq_rows} rows")
        assert pred_rows == args.rows + args.cdf_rows - 4
        assert dlq_rows == 4


if __name__ == "__main__":
    main()

