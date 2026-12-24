from __future__ import annotations

import inspect
import uuid
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import DeltaError

from deltavram.checkpoint import CheckpointStore
from deltavram.delta_stream import DeltaVRAMStream
from deltavram.pipeline.config import PipelineConfig
from deltavram.pipeline.manifest import (
    ModelManifest,
    get_delta_table_version,
    verify_manifest,
)
from deltavram.pipeline.models import load_model_from_manifest
from deltavram.pipeline.trainer import resolve_device
from deltavram.telemetry import StreamTelemetryRecord, TelemetryTracker

_CDF_CHANGE_TYPES = ("insert", "update_postimage")


@dataclass(slots=True)
class ScoreResult:
    run_id: str
    effective_mode: Literal["snapshot", "cdf", "noop"]
    source_start_version: int
    source_end_version: int
    rows_scored: int
    quarantined_rows: int
    batches_scored: int
    model_sha256: str
    target_table: str
    dlq_table: str
    telemetry_record: StreamTelemetryRecord | None


def _is_remote_uri(uri: str) -> bool:
    return uri.startswith(("s3://", "abfss://", "abfs://", "gs://", "dbfs:/"))


def _delta_table_exists(uri: str, storage_options: dict[str, str] | None = None) -> bool:
    if not _is_remote_uri(uri):
        return (Path(uri) / "_delta_log").exists()
    return get_delta_table_version(uri, storage_options) is not None

def _normalize_arrow_view_types(tbl: pa.Table) -> pa.Table:
    """Cast Arrow string_view/binary_view columns to string/binary for PyArrow compute compatibility."""
    is_str_view = getattr(pa.types, "is_string_view", None)
    is_bin_view = getattr(pa.types, "is_binary_view", None)
    if is_str_view is None and is_bin_view is None:
        return tbl

    needs_cast = False
    new_fields: list[pa.Field] = []
    for field in tbl.schema:
        if is_str_view is not None and is_str_view(field.type):
            new_fields.append(field.with_type(pa.string()))
            needs_cast = True
        elif is_bin_view is not None and is_bin_view(field.type):
            new_fields.append(field.with_type(pa.binary()))
            needs_cast = True
        else:
            new_fields.append(field)

    return tbl.cast(pa.schema(new_fields)) if needs_cast else tbl


def _to_pyarrow_table(obj: Any) -> pa.Table:
    """Convert any deltalake / arro3 stream or table into a compute-safe pyarrow.Table."""
    if isinstance(obj, pa.Table):
        tbl = obj
    elif hasattr(obj, "__arrow_c_stream__"):
        tbl = pa.RecordBatchReader.from_stream(obj).read_all()
    elif hasattr(obj, "read_all"):
        read_obj = obj.read_all()
        if isinstance(read_obj, pa.Table):
            tbl = read_obj
        elif hasattr(read_obj, "__arrow_c_stream__"):
            tbl = pa.RecordBatchReader.from_stream(read_obj).read_all()
        else:
            tbl = pa.table(read_obj)
    else:
        tbl = pa.table(obj)
    return _normalize_arrow_view_types(tbl)


def _read_delta_columns(
    dt: DeltaTable,
    columns: list[str],
) -> pa.Table:
    """Read columns via DataFusion when supported (honors Deletion Vectors & Column Mapping)."""
    sig = inspect.signature(dt.to_pyarrow_table)
    if "engine" in sig.parameters:
        try:
            return _to_pyarrow_table(dt.to_pyarrow_table(columns=columns, engine="datafusion"))
        except TypeError:
            pass
    try:
        return _to_pyarrow_table(dt.to_pyarrow_table(columns=columns))
    except Exception:
        return _normalize_arrow_view_types(dt.to_pyarrow_dataset().to_table(columns=columns))


def _read_cdf_table(
    dt: DeltaTable,
    *,
    starting_version: int,
    ending_version: int,
    id_col: str,
    feature_col: str,
) -> pa.Table:
    try:
        raw_cdf = dt.load_cdf(starting_version=starting_version, ending_version=ending_version)
    except DeltaError as exc:
        raise RuntimeError(
            f"Failed to read Delta Change Data Feed for versions {starting_version}..{ending_version}. "
            "Ensure 'delta.enableChangeDataFeed' is enabled on source_table or set score.mode='snapshot'."
        ) from exc

    tbl = _to_pyarrow_table(raw_cdf)
    if tbl.num_rows == 0:
        return pa.table({id_col: pa.array([], type=pa.int64()), feature_col: pa.array([])})

    keep_mask = pc.is_in(
        tbl.column("_change_type"),
        value_set=pa.array(list(_CDF_CHANGE_TYPES), type=pa.string()),
    )
    keep_cols = [id_col, feature_col]
    if "_commit_version" in tbl.column_names:
        keep_cols.append("_commit_version")

    filtered = tbl.select(keep_cols).filter(keep_mask)
    if filtered.num_rows == 0:
        return filtered.select([id_col, feature_col])

    # Sort ascending by _commit_version so later updates always win deduplication
    if "_commit_version" in filtered.column_names:
        sort_idx = pc.sort_indices(filtered, sort_keys=[("_commit_version", "ascending")])
        filtered = filtered.take(sort_idx)

    return filtered.select([id_col, feature_col])

def _extract_and_validate_batch(
    rb: pa.RecordBatch,
    *,
    id_col: str,
    feature_col: str,
    feature_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Split a RecordBatch into:
      (valid_ids, valid_features_f32, bad_ids, bad_reasons)
    Handles both FixedSizeListArray and ListArray, nulls, wrong dimensions, and NaN/Inf.
    """
    ids_np = rb.column(id_col).to_numpy(zero_copy_only=False)
    feat_col = rb.column(feature_col)
    n_rows = len(ids_np)

    if n_rows == 0:
        empty_f = np.empty((0, feature_dim), dtype=np.float32)
        return ids_np, empty_f, ids_np, []

    # Fast path: FixedSizeListArray with zero null rows/elements
    if (
        pa.types.is_fixed_size_list(feat_col.type)
        and feat_col.type.list_size == feature_dim
        and feat_col.null_count == 0
        and feat_col.values.null_count == 0
    ):
        x_np = np.array(
            feat_col.values.to_numpy(zero_copy_only=False),
            dtype=np.float32,
            copy=True,
        ).reshape(n_rows, feature_dim)
        finite_mask = np.isfinite(x_np).all(axis=1)
        if bool(finite_mask.all()):
            return ids_np, x_np, ids_np[:0], []
        bad_mask = ~finite_mask
        bad_ids = ids_np[bad_mask]
        bad_reasons = ["non_finite_features"] * len(bad_ids)
        return ids_np[finite_mask], x_np[finite_mask], bad_ids, bad_reasons

    # Fallback path: ListArray or FixedSizeListArray containing nulls / wrong vector lengths
    py_rows = feat_col.to_pylist()
    valid_indices: list[int] = []
    valid_vecs: list[np.ndarray] = []
    bad_indices: list[int] = []
    bad_reasons: list[str] = []

    for idx, row in enumerate(py_rows):
        if row is None or len(row) != feature_dim or any(v is None for v in row):
            bad_indices.append(idx)
            bad_reasons.append("null_or_wrong_dim_features")
            continue
        vec = np.asarray(row, dtype=np.float32)
        if not bool(np.isfinite(vec).all()):
            bad_indices.append(idx)
            bad_reasons.append("non_finite_features")
            continue
        valid_indices.append(idx)
        valid_vecs.append(vec)

    if valid_vecs:
        valid_ids = ids_np[valid_indices]
        valid_x = np.stack(valid_vecs, axis=0)
    else:
        valid_ids = ids_np[:0]
        valid_x = np.empty((0, feature_dim), dtype=np.float32)

    bad_ids = ids_np[bad_indices] if bad_indices else ids_np[:0]
    return valid_ids, valid_x, bad_ids, bad_reasons


def _dedup_last_by_id(ids: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(ids) <= 1:
        return ids, preds
    _, rev_idx = np.unique(ids[::-1], return_index=True)
    keep_idx = np.sort((len(ids) - 1) - rev_idx)
    return ids[keep_idx], preds[keep_idx]


def _preds_to_arrow_array(preds: np.ndarray, output_dim: int) -> pa.Array:
    arr = np.asarray(preds, dtype=np.float32)
    if output_dim == 1:
        return pa.array(arr.reshape(-1), type=pa.float32())
    arr2d = arr.reshape(-1, output_dim)
    return pa.FixedSizeListArray.from_arrays(
        pa.array(arr2d.reshape(-1), type=pa.float32()),
        list_size=output_dim,
    )


def _flush_predictions_merge(
    *,
    sink_uri: str,
    id_col: str,
    score_col: str,
    output_dim: int,
    ids: np.ndarray,
    preds: np.ndarray,
    run_id: str,
    source_version: int,
    model_sha256: str,
    storage_options: dict[str, str] | None,
) -> int:
    if len(ids) == 0:
        return 0

    ids, preds = _dedup_last_by_id(ids, preds)
    n_rows = len(ids)
    scored_at = datetime.now(timezone.utc).isoformat()

    out_table = pa.table(
        {
            id_col: pa.array(ids),
            score_col: _preds_to_arrow_array(preds, output_dim),
            "_deltavram_run_id": pa.array([run_id] * n_rows, type=pa.string()),
            "_source_delta_version": pa.array([source_version] * n_rows, type=pa.int64()),
            "_model_sha256": pa.array([model_sha256] * n_rows, type=pa.string()),
            "_scored_at_utc": pa.array([scored_at] * n_rows, type=pa.string()),
        }
    )

    if not _delta_table_exists(sink_uri, storage_options):
        write_deltalake(
            sink_uri,
            out_table,
            mode="error",
            storage_options=storage_options or None,
        )
        return n_rows

    dt_sink = DeltaTable(sink_uri, storage_options=storage_options or None)
    (
        dt_sink.merge(
            source=out_table,
            predicate=f"t.{id_col} = s.{id_col}",
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute()
    )
    return n_rows


def _flush_dlq_append(
    *,
    dlq_uri: str,
    id_col: str,
    bad_ids: np.ndarray,
    reasons: list[str],
    run_id: str,
    source_version: int,
    model_sha256: str,
    storage_options: dict[str, str] | None,
) -> int:
    n_rows = len(bad_ids)
    if n_rows == 0:
        return 0

    quarantined_at = datetime.now(timezone.utc).isoformat()
    dlq_table = pa.table(
        {
            id_col: pa.array(bad_ids),
            "reason": pa.array(reasons, type=pa.string()),
            "_deltavram_run_id": pa.array([run_id] * n_rows, type=pa.string()),
            "_source_delta_version": pa.array([source_version] * n_rows, type=pa.int64()),
            "_model_sha256": pa.array([model_sha256] * n_rows, type=pa.string()),
            "_quarantined_at_utc": pa.array([quarantined_at] * n_rows, type=pa.string()),
        }
    )

    exists = _delta_table_exists(dlq_uri, storage_options)
    write_deltalake(
        dlq_uri,
        dlq_table,
        mode="append" if exists else "error",
        storage_options=storage_options or None,
    )
    return n_rows


def _iter_scored_batches(
    *,
    cfg: PipelineConfig,
    manifest: ModelManifest,
    model: torch.nn.Module,
    source_table: pa.Table,
    device: torch.device,
    storage_options: dict[str, str] | None,
    dlq_id_chunks: list[np.ndarray],
    dlq_reasons: list[str],
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """
    Yield (valid_ids, predictions_f32) chunks.
    Uses DeltaVRAMStream's triple-buffered PinnedVRAMRingBuffer on CUDA and direct
    torch.no_grad() inference on CPU.
    """
    batch_size = cfg.score.batch_size
    feature_dim = cfg.data.feature_dim
    output_dim = manifest.output_dim
    id_col = cfg.data.id_col
    feature_col = cfg.data.feature_col
    quarantine = cfg.score.quarantine_non_finite

    pending_ids: deque[np.ndarray] = deque()

    def _valid_feature_producer() -> Iterator[np.ndarray]:
        for rb in source_table.to_batches(max_chunksize=batch_size):
            valid_ids, valid_x, bad_ids, bad_reasons = _extract_and_validate_batch(
                rb,
                id_col=id_col,
                feature_col=feature_col,
                feature_dim=feature_dim,
            )
            if len(bad_ids) > 0:
                if not quarantine:
                    raise ValueError(
                        f"Encountered {len(bad_ids)} malformed/non-finite rows "
                        "while score.quarantine_non_finite=false."
                    )
                dlq_id_chunks.append(bad_ids)
                dlq_reasons.extend(bad_reasons)

            if len(valid_ids) > 0:
                pending_ids.append(valid_ids)
                yield valid_x

    def _consumer_fn(gpu_x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = model(gpu_x).to(dtype=torch.float32)
            if out.ndim == 1:
                out = out.unsqueeze(-1)
            return out

    if device.type == "cuda":
        with DeltaVRAMStream(
            cfg.data.source_table,
            feature_col=feature_col,
            feature_dim=feature_dim,
            id_col=id_col,
            batch_size=batch_size,
            in_dtype=torch.float16,
            host_dtype=torch.float32,
            num_slots=cfg.score.ring_slots,
            device=device,
            storage_options=storage_options,
        ) as stream:
            with stream._acquire_ring(torch.float32) as ring:
                for out_np in ring.stream_to_host(
                    _valid_feature_producer(),
                    consumer_fn=_consumer_fn,
                    out_shape=(output_dim,),
                    out_dtype=torch.float32,
                ):
                    ids_chunk = pending_ids.popleft()
                    assert len(ids_chunk) == len(out_np), (
                        f"ID/output batch alignment mismatch: {len(ids_chunk)} != {len(out_np)}"
                    )
                    yield ids_chunk, out_np
    else:
        for x_np in _valid_feature_producer():
            ids_chunk = pending_ids.popleft()
            with torch.no_grad():
                x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float16)
                out_t = model(x_t).to(dtype=torch.float32)
                if out_t.ndim == 1:
                    out_t = out_t.unsqueeze(-1)
                out_np = out_t.cpu().numpy()
            yield ids_chunk, out_np


def run_score(cfg: PipelineConfig) -> ScoreResult:
    cfg.validate()

    # Verify cryptographic SHA-256 weight integrity BEFORE touching GPU VRAM
    manifest, model_path = verify_manifest(cfg.manifest_path)
    if manifest.feature_dim != cfg.data.feature_dim:
        raise ValueError(
            f"Config data.feature_dim={cfg.data.feature_dim} does not match "
            f"manifest.feature_dim={manifest.feature_dim}."
        )

    storage_opts = cfg.data.storage_options or None
    current_version = get_delta_table_version(cfg.data.source_table, storage_opts)
    if current_version is None:
        raise FileNotFoundError(f"Source Delta table not found: {cfg.data.source_table}")

    ckpt_store = CheckpointStore(cfg.score.checkpoint_path)
    existing_ckpt = ckpt_store.load()

    effective_mode: Literal["snapshot", "cdf", "noop"]
    if cfg.score.mode == "snapshot":
        effective_mode = "snapshot"
        start_version = current_version
        end_version = current_version
    else:
        if existing_ckpt is None:
            # First run in CDF mode auto-bootstraps from current snapshot
            effective_mode = "snapshot"
            start_version = current_version
            end_version = current_version
        else:
            next_ver = (
                existing_ckpt.cdf_next_version
                if existing_ckpt.cdf_next_version is not None
                else existing_ckpt.delta_version + 1
            )
            if next_ver > current_version:
                effective_mode = "noop"
                start_version = current_version
                end_version = current_version
            else:
                effective_mode = "cdf"
                start_version = next_ver
                end_version = current_version

    run_id = f"score_{uuid.uuid4().hex[:12]}"
    device = resolve_device(cfg.score.device)
    tracker_device = device if device.type == "cuda" else ("cuda:0" if torch.cuda.is_available() else "cpu")
    jsonl_path = cfg.telemetry.jsonl_path if cfg.telemetry.enabled else None

    telemetry_extra: dict[str, Any] = {
        "pipeline_name": cfg.pipeline_name,
        "stage": "score",
        "score_run_id": run_id,
        "effective_mode": effective_mode,
        "model_sha256": manifest.model_sha256,
        "train_run_id": manifest.run_id,
        "train_source_delta_version": manifest.source_delta_version,
        "compression": manifest.compression,
        "quarantined_rows": 0,
        "device": str(device),
    }

    rows_scored = 0
    quarantined_rows = 0
    batches_scored = 0

    with TelemetryTracker(
        mode=f"score_{effective_mode}",
        table_uri=cfg.data.source_table,
        jsonl_path=jsonl_path,
        device=tracker_device,
        sample_power=cfg.telemetry.enabled and device.type == "cuda" and effective_mode != "noop",
        power_interval_sec=cfg.telemetry.sample_interval_ms / 1000.0,
        extra=telemetry_extra,
    ) as tracker:
        if effective_mode == "noop":
            tracker.set_counts(
                rows=0,
                batches=0,
                read_engine="noop",
                start_version=start_version,
                end_version=end_version,
                skipped_rows=0,
            )
        else:
            model = load_model_from_manifest(manifest, model_path, device=device)
            dt = DeltaTable(
                cfg.data.source_table,
                version=end_version,
                storage_options=storage_opts,
            )
            if effective_mode == "snapshot":
                source_arrow = _read_delta_columns(dt, [cfg.data.id_col, cfg.data.feature_col])
            else:
                source_arrow = _read_cdf_table(
                    dt,
                    starting_version=start_version,
                    ending_version=end_version,
                    id_col=cfg.data.id_col,
                    feature_col=cfg.data.feature_col,
                )

            buf_ids: list[np.ndarray] = []
            buf_preds: list[np.ndarray] = []
            buf_rows = 0
            dlq_id_chunks: list[np.ndarray] = []
            dlq_reasons: list[str] = []

            def _flush_buffers() -> None:
                nonlocal buf_rows, rows_scored
                if not buf_ids:
                    return
                merged_ids = np.concatenate(buf_ids, axis=0)
                merged_preds = np.concatenate(buf_preds, axis=0)
                _flush_predictions_merge(
                    sink_uri=cfg.data.target_table,
                    id_col=cfg.data.id_col,
                    score_col=cfg.score.score_col,
                    output_dim=manifest.output_dim,
                    ids=merged_ids,
                    preds=merged_preds,
                    run_id=run_id,
                    source_version=end_version,
                    model_sha256=manifest.model_sha256,
                    storage_options=storage_opts,
                )
                rows_scored += len(merged_ids)
                buf_ids.clear()
                buf_preds.clear()
                buf_rows = 0

            for ids_chunk, preds_chunk in _iter_scored_batches(
                cfg=cfg,
                manifest=manifest,
                model=model,
                source_table=source_arrow,
                device=device,
                storage_options=storage_opts,
                dlq_id_chunks=dlq_id_chunks,
                dlq_reasons=dlq_reasons,
            ):
                # Guard against non-finite model outputs
                pred_finite = np.isfinite(preds_chunk).all(axis=1)
                if not bool(pred_finite.all()):
                    bad_pred_ids = ids_chunk[~pred_finite]
                    if not cfg.score.quarantine_non_finite:
                        raise ValueError(
                            f"Model emitted {len(bad_pred_ids)} non-finite predictions "
                            "while score.quarantine_non_finite=false."
                        )
                    dlq_id_chunks.append(bad_pred_ids)
                    dlq_reasons.extend(["non_finite_prediction"] * len(bad_pred_ids))
                    ids_chunk = ids_chunk[pred_finite]
                    preds_chunk = preds_chunk[pred_finite]

                if len(ids_chunk) > 0:
                    buf_ids.append(ids_chunk)
                    buf_preds.append(preds_chunk)
                    buf_rows += len(ids_chunk)
                    batches_scored += 1

                if buf_rows >= cfg.score.commit_every_rows:
                    _flush_buffers()

            _flush_buffers()

            if dlq_id_chunks:
                all_bad_ids = np.concatenate(dlq_id_chunks, axis=0)
                quarantined_rows = _flush_dlq_append(
                    dlq_uri=cfg.data.dlq_table,
                    id_col=cfg.data.id_col,
                    bad_ids=all_bad_ids,
                    reasons=dlq_reasons,
                    run_id=run_id,
                    source_version=end_version,
                    model_sha256=manifest.model_sha256,
                    storage_options=storage_opts,
                )

            ckpt_mode: Literal["snapshot", "cdf"] = "cdf" if effective_mode == "cdf" else "snapshot"
            ckpt_store.save(
                mode=ckpt_mode,
                table_uri=cfg.data.source_table,
                delta_version=end_version,
                rows_committed=rows_scored,
                cdf_next_version=end_version + 1,
            )

            tracker.extra["quarantined_rows"] = quarantined_rows
            tracker.set_counts(
                rows=rows_scored,
                batches=batches_scored,
                read_engine="deltavram_ring_buffer" if device.type == "cuda" else "pyarrow_cpu",
                start_version=start_version,
                end_version=end_version,
                skipped_rows=quarantined_rows,
            )

    return ScoreResult(
        run_id=run_id,
        effective_mode=effective_mode,
        source_start_version=start_version,
        source_end_version=end_version,
        rows_scored=rows_scored,
        quarantined_rows=quarantined_rows,
        batches_scored=batches_scored,
        model_sha256=manifest.model_sha256,
        target_table=cfg.data.target_table,
        dlq_table=cfg.data.dlq_table,
        telemetry_record=tracker.record,
    )
