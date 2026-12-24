from __future__ import annotations

import copy
import inspect
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
import torch.nn as nn
from deltalake import DeltaTable

from deltavram.loader import DeltaVRAMLoader
from deltavram.pipeline.config import PipelineConfig
from deltavram.pipeline.manifest import (
    ModelManifest,
    get_delta_table_version,
    save_manifest,
)
from deltavram.pipeline.models import (
    build_model,
    compress_model_subbit,
    save_model_safetensors,
)
from deltavram.telemetry import StreamTelemetryRecord, TelemetryTracker


@dataclass(slots=True)
class TrainResult:
    run_id: str
    manifest: ModelManifest
    manifest_path: Path
    model_path: Path
    rows_trained: int
    skipped_rows: int
    batches: int
    epochs: int
    train_loss: float
    val_loss: float | None
    fp16_vs_packed_max_abs_diff: float | None
    fp16_vs_packed_mean_abs_diff: float | None
    telemetry_record: StreamTelemetryRecord | None


def resolve_device(device_spec: str) -> torch.device:
    spec = device_spec.lower().strip()
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Device 'cuda' requested, but CUDA is not available.")
        return torch.device("cuda:0")
    if spec == "cpu":
        return torch.device("cpu")
    return torch.device(spec)


def _extract_feature_matrix(col: pa.Array | pa.ChunkedArray, feature_dim: int) -> np.ndarray:
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_fixed_size_list(arr.type):
        flat = arr.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        return flat.reshape(len(arr), feature_dim)
    rows = [np.asarray(v, dtype=np.float32) for v in arr.to_pylist()]
    if not rows:
        return np.empty((0, feature_dim), dtype=np.float32)
    return np.stack(rows, axis=0)


def _extract_label_array(col: pa.Array | pa.ChunkedArray, output_dim: int) -> np.ndarray:
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if output_dim > 1 or pa.types.is_fixed_size_list(arr.type) or pa.types.is_list(arr.type):
        return np.array(_extract_feature_matrix(arr, output_dim), copy=True)
    return np.array(arr.to_numpy(zero_copy_only=False), dtype=np.float32, copy=True)


def _read_delta_arrow_cpu(dt: DeltaTable, columns: list[str]) -> pa.Table:
    sig = inspect.signature(dt.to_pyarrow_table)
    if "engine" in sig.parameters:
        raw = dt.to_pyarrow_table(columns=columns, engine="datafusion")
    else:
        raw = dt.to_pyarrow_table(columns=columns)
    if isinstance(raw, pa.Table):
        return raw
    if hasattr(raw, "__arrow_c_stream__"):
        return pa.RecordBatchReader.from_stream(raw).read_all()
    return pa.table(raw)


def _iter_cpu_batches(
    *,
    table_uri: str,
    version: int,
    feature_col: str,
    label_col: str,
    feature_dim: int,
    output_dim: int,
    batch_size: int,
    storage_options: dict[str, str] | None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    dt = DeltaTable(table_uri, version=version, storage_options=storage_options or None)
    table = _read_delta_arrow_cpu(dt, [feature_col, label_col])
    for rb in table.to_batches(max_chunksize=batch_size):
        x_np = np.array(_extract_feature_matrix(rb.column(feature_col), feature_dim), copy=True)
        y_np = _extract_label_array(rb.column(label_col), output_dim)
        yield torch.from_numpy(x_np), torch.from_numpy(y_np)


def _iter_epoch_batches(
    cfg: PipelineConfig,
    *,
    version: int,
    epoch: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    assert cfg.data.label_col is not None
    storage_opts = cfg.data.storage_options or None

    if device.type == "cuda":
        loader = DeltaVRAMLoader(
            cfg.data.source_table,
            feature_col=cfg.data.feature_col,
            feature_dim=cfg.data.feature_dim,
            label_col=cfg.data.label_col,
            batch_size=cfg.train.batch_size,
            dtype=torch.float32,
            host_dtype=torch.float32,
            label_dtype=torch.float32,
            version=version,
            shuffle=True,
            seed=cfg.train.seed + epoch,
            clone_output=True,
            device=device,
            storage_options=storage_opts,
        )
        for batch in loader:
            assert batch.labels is not None
            yield batch.features, batch.labels
    else:
        yield from _iter_cpu_batches(
            table_uri=cfg.data.source_table,
            version=version,
            feature_col=cfg.data.feature_col,
            label_col=cfg.data.label_col,
            feature_dim=cfg.data.feature_dim,
            output_dim=cfg.model.output_dim,
            batch_size=cfg.train.batch_size,
            storage_options=storage_opts,
        )


def _normalize_labels(y: torch.Tensor, output_dim: int) -> torch.Tensor:
    y = y.to(dtype=torch.float32)
    if y.ndim == 1 and output_dim == 1:
        return y.unsqueeze(-1)
    return y


def _build_loss_fn(loss_name: str) -> nn.Module:
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unsupported train.loss={loss_name!r}")


def run_train(cfg: PipelineConfig) -> TrainResult:
    cfg.validate()
    if not cfg.data.label_col:
        raise ValueError("data.label_col must be configured to run `deltavram train`.")

    device = resolve_device(cfg.train.device)
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    storage_opts = cfg.data.storage_options or None
    source_version = get_delta_table_version(cfg.data.source_table, storage_opts)
    if source_version is None:
        raise FileNotFoundError(f"Source Delta table not found: {cfg.data.source_table}")

    run_id = f"train_{uuid.uuid4().hex[:12]}"
    model = build_model(cfg.model, feature_dim=cfg.data.feature_dim).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
    loss_fn = _build_loss_fn(cfg.train.loss)

    # TelemetryTracker calls torch.cuda.synchronize(self.device) if CUDA is available,
    # so pass a valid CUDA handle only when CUDA is present while keeping power sampling GPU-only.
    tracker_device = device if device.type == "cuda" else ("cuda:0" if torch.cuda.is_available() else "cpu")
    jsonl_path = cfg.telemetry.jsonl_path if cfg.telemetry.enabled else None

    rows_trained = 0
    skipped_rows = 0
    total_batches = 0
    last_epoch_loss_sum = 0.0
    last_epoch_samples = 0
    val_x: torch.Tensor | None = None
    val_y: torch.Tensor | None = None

    with TelemetryTracker(
        mode="train",
        table_uri=cfg.data.source_table,
        jsonl_path=jsonl_path,
        device=tracker_device,
        sample_power=cfg.telemetry.enabled and device.type == "cuda",
        power_interval_sec=cfg.telemetry.sample_interval_ms / 1000.0,
        extra={
            "pipeline_name": cfg.pipeline_name,
            "stage": "train",
            "train_run_id": run_id,
            "compression": cfg.model.compression,
            "device": str(device),
        },
    ) as tracker:
        model.train()
        for epoch in range(cfg.train.epochs):
            epoch_loss_sum = 0.0
            epoch_samples = 0

            for x_raw, y_raw in _iter_epoch_batches(cfg, version=source_version, epoch=epoch, device=device):
                x = x_raw.to(device=device, dtype=torch.float32)
                y = _normalize_labels(y_raw.to(device=device), cfg.model.output_dim)

                finite_mask = torch.isfinite(x).all(dim=1) & torch.isfinite(y).all(dim=1)
                n_bad = int((~finite_mask).sum().item())
                if n_bad > 0:
                    skipped_rows += n_bad
                    x = x[finite_mask]
                    y = y[finite_mask]
                if x.shape[0] == 0:
                    continue

                # Hold out a deterministic validation slice from the first clean batch of epoch 0
                if val_x is None and cfg.train.val_fraction > 0.0 and x.shape[0] >= 4:
                    n_val = max(1, int(round(x.shape[0] * cfg.train.val_fraction)))
                    if n_val < x.shape[0]:
                        val_x = x[:n_val].detach().clone()
                        val_y = y[:n_val].detach().clone()
                        x = x[n_val:]
                        y = y[n_val:]

                optimizer.zero_grad(set_to_none=True)
                preds = model(x)
                loss = loss_fn(preds, y)
                loss.backward()
                optimizer.step()

                n_rows = int(x.shape[0])
                epoch_loss_sum += float(loss.detach().item()) * n_rows
                epoch_samples += n_rows
                rows_trained += n_rows
                total_batches += 1

            last_epoch_loss_sum = epoch_loss_sum
            last_epoch_samples = epoch_samples

        if last_epoch_samples == 0:
            raise RuntimeError("No finite training rows were found in the source Delta table.")

        final_train_loss = last_epoch_loss_sum / last_epoch_samples

        # Build FP16 reference for validation loss and quantization drift measurement
        model.eval()
        fp16_ref = copy.deepcopy(model).to(device=device, dtype=torch.float16).eval()

        val_loss: float | None = None
        ref_preds: torch.Tensor | None = None
        if val_x is not None and val_y is not None:
            with torch.no_grad():
                ref_preds = fp16_ref(val_x.to(dtype=torch.float16)).float()
                val_loss = float(loss_fn(ref_preds, val_y).item())

        compressed_layers: dict[str, dict[str, object]] = {}
        if cfg.model.compression == "subbit":
            packed_model, compressed_layers = compress_model_subbit(
                copy.deepcopy(model).to(device=device),
                rank=cfg.model.rank,
            )
        else:
            packed_model = fp16_ref

        max_abs_diff: float | None = None
        mean_abs_diff: float | None = None
        if val_x is not None and ref_preds is not None:
            with torch.no_grad():
                packed_preds = packed_model(val_x.to(dtype=torch.float16)).float()
                diff = (ref_preds - packed_preds).abs()
                max_abs_diff = float(diff.max().item())
                mean_abs_diff = float(diff.mean().item())

            if cfg.train.max_drift_tol > 0.0 and mean_abs_diff > cfg.train.max_drift_tol:
                raise RuntimeError(
                    f"Packed model mean abs drift {mean_abs_diff:.6f} exceeds "
                    f"train.max_drift_tol={cfg.train.max_drift_tol:.6f} "
                    f"(max_abs_diff={max_abs_diff:.6f})."
                )

        model_path, model_sha256 = save_model_safetensors(packed_model, cfg.model_path)
        manifest = ModelManifest(
            pipeline_name=cfg.pipeline_name,
            run_id=run_id,
            source_table=cfg.data.source_table,
            source_delta_version=source_version,
            model_file=model_path.name,
            model_sha256=model_sha256,
            architecture=cfg.model.architecture,
            feature_dim=cfg.data.feature_dim,
            hidden_dim=cfg.model.hidden_dim,
            output_dim=cfg.model.output_dim,
            compression=cfg.model.compression,
            rank=cfg.model.rank,
            train_loss=final_train_loss,
            fp16_vs_packed_max_abs_diff=max_abs_diff,
            fp16_vs_packed_mean_abs_diff=mean_abs_diff,
            extra={
                "compressed_layers": compressed_layers,
                "val_loss": val_loss,
                "rows_trained": rows_trained,
                "skipped_rows": skipped_rows,
                "epochs": cfg.train.epochs,
            },
        )
        manifest_path = save_manifest(manifest, cfg.manifest_path)

        tracker.set_counts(
            rows=rows_trained,
            batches=total_batches,
            read_engine="deltavram_loader" if device.type == "cuda" else "pyarrow_cpu",
            start_version=source_version,
            end_version=source_version,
            skipped_rows=skipped_rows,
        )

    return TrainResult(
        run_id=run_id,
        manifest=manifest,
        manifest_path=manifest_path,
        model_path=model_path,
        rows_trained=rows_trained,
        skipped_rows=skipped_rows,
        batches=total_batches,
        epochs=cfg.train.epochs,
        train_loss=final_train_loss,
        val_loss=val_loss,
        fp16_vs_packed_max_abs_diff=max_abs_diff,
        fp16_vs_packed_mean_abs_diff=mean_abs_diff,
        telemetry_record=tracker.record,
    )
