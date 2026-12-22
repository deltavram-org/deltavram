"""Zero-JVM Delta Lake Snapshot & Change Data Feed (CDF) to GPU VRAM streamer."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Literal, Sequence, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import DeltaProtocolError

from .checkpoint import CheckpointStore
from .ring_buffer import PinnedVRAMRingBuffer

_T = TypeVar("_T")
ReadEngine = Literal["auto", "pyarrow", "datafusion"]


@dataclass(frozen=True)
class StreamRunStats:
    mode: Literal["snapshot", "cdf"]
    start_version: int
    end_version: int
    batches_committed: int
    rows_committed: int
    skipped_rows: int
    wall_ms: float
    read_engine: str = "pyarrow_dataset"


def _prefetch_iter(source: Iterable[_T], maxsize: int = 3) -> Iterator[_T]:
    """Run GIL-releasing Arrow/Parquet decoding on a background thread with bounded backpressure."""
    q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=maxsize)
    stop_event = threading.Event()

    def _worker() -> None:
        try:
            for item in source:
                while not stop_event.is_set():
                    try:
                        q.put(("item", item), timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if stop_event.is_set():
                    return
            while not stop_event.is_set():
                try:
                    q.put(("done", None), timeout=0.05)
                    break
                except queue.Full:
                    continue
        except BaseException as exc:
            while not stop_event.is_set():
                try:
                    q.put(("error", exc), timeout=0.05)
                    break
                except queue.Full:
                    continue

    worker = threading.Thread(target=_worker, name="deltavram-prefetch", daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = q.get()
            if kind == "item":
                yield payload
            elif kind == "done":
                break
            elif kind == "error":
                raise payload
    finally:
        stop_event.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        worker.join(timeout=5.0)


def _normalize_arrow_table(tbl: pa.Table) -> pa.Table:
    """Cast Arrow view types (`string_view`, `binary_view`) so sort/filter/numpy never fail."""
    cols: list[pa.ChunkedArray] = []
    changed = False
    for idx in range(tbl.num_columns):
        col = tbl.column(idx)
        if pa.types.is_string_view(col.type):
            col = pc.cast(col, pa.string())
            changed = True
        elif pa.types.is_binary_view(col.type):
            col = pc.cast(col, pa.binary())
            changed = True
        cols.append(col)
    return pa.Table.from_arrays(cols, names=tbl.column_names) if changed else tbl


def _arrow_feature_torch_dtype(arrow_type: pa.DataType) -> torch.dtype:
    """Map an Arrow vector column's element type to its matching PyTorch host staging dtype."""
    if (
        pa.types.is_fixed_size_list(arrow_type)
        or pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
    ):
        val_type = arrow_type.value_type
    else:
        val_type = arrow_type

    if pa.types.is_float32(val_type):
        return torch.float32
    if pa.types.is_float64(val_type):
        return torch.float64
    if pa.types.is_float16(val_type):
        return torch.float16
    if pa.types.is_int64(val_type):
        return torch.int64
    if pa.types.is_int32(val_type):
        return torch.int32
    return torch.float32


def arrow_vector_column_to_numpy(
    col: pa.Array | pa.ChunkedArray,
    expected_dim: int,
) -> np.ndarray:
    """
    Extract a 2D dense NumPy array `(N, expected_dim)` from an Arrow vector column.

    Supports both `FixedSizeListArray` (zero-copy slice) and variable `ListArray` /
    `LargeListArray` (standard Spark `ARRAY<FLOAT>`), respecting non-zero Arrow slice offsets.
    """
    if isinstance(col, pa.ChunkedArray):
        arr = col.combine_chunks()
    else:
        arr = col

    n_rows = len(arr)
    if n_rows == 0:
        return np.empty((0, expected_dim), dtype=np.float32)

    if arr.null_count > 0:
        raise ValueError(f"Feature column contains {arr.null_count} null rows; nulls are unsupported")

    col_type = arr.type

    if pa.types.is_fixed_size_list(col_type):
        list_size = col_type.list_size
        if list_size != expected_dim:
            raise ValueError(f"FixedSizeList width {list_size} != expected_dim {expected_dim}")
        flat = arr.values.slice(arr.offset * list_size, n_rows * list_size)
        if flat.null_count > 0:
            raise ValueError("Feature vector contains null elements")
        return flat.to_numpy(zero_copy_only=False).reshape(n_rows, expected_dim)

    if pa.types.is_list(col_type) or pa.types.is_large_list(col_type):
        offsets = arr.offsets.to_numpy(zero_copy_only=False)
        widths = np.diff(offsets)
        if not np.all(widths == expected_dim):
            bad = np.unique(widths[widths != expected_dim])[:5].tolist()
            raise ValueError(
                f"Variable-length list widths {bad} do not match expected_dim={expected_dim}"
            )
        start = int(offsets[0])
        length = int(offsets[-1] - offsets[0])
        flat = arr.values.slice(start, length)
        if flat.null_count > 0:
            raise ValueError("Feature vector contains null elements")
        return flat.to_numpy(zero_copy_only=False).reshape(n_rows, expected_dim)

    raise TypeError(
        f"Unsupported feature column Arrow type: {col_type}. "
        "Expected FixedSizeList, List, or LargeList of floats."
    )


def _slice_record_batch(batch: pa.RecordBatch, max_rows: int) -> Iterator[pa.RecordBatch]:
    """Zero-copy slice an Arrow RecordBatch into chunks of at most `max_rows`."""
    n = batch.num_rows
    for offset in range(0, n, max_rows):
        yield batch.slice(offset, min(max_rows, n - offset))


def _numpy_to_delta_arrow_array(arr: np.ndarray) -> pa.Array:
    """
    Convert GPU output NumPy array to a Delta Lake Parquet-compatible Arrow array.
    Casts float16 -> float32 because Delta Lake protocol does not support halffloat.
    """
    if arr.dtype == np.float16:
        arr = arr.astype(np.float32)
    arr = np.ascontiguousarray(arr)

    if arr.ndim == 1:
        return pa.array(arr)
    if arr.ndim == 2:
        n_rows, dim = arr.shape
        return pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), list_size=dim)
    raise ValueError(f"Expected 1D or 2D output array for Delta sink, got shape {arr.shape}")


def _dedup_last_by_id(ids: np.ndarray, outputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the last occurrence of each ID in a batch so Delta MERGE never sees duplicate keys."""
    if len(ids) <= 1:
        return ids, outputs
    _, rev_idx = np.unique(ids[::-1], return_index=True)
    keep_idx = np.sort((len(ids) - 1) - rev_idx)
    return ids[keep_idx], outputs[keep_idx]


def _write_sink_batch(
    sink_uri: str | Path,
    id_col: str,
    out_col: str,
    ids: np.ndarray,
    outputs: np.ndarray,
    sink_mode: Literal["append", "merge"],
    storage_options: dict[str, str] | None = None,
) -> None:
    """Write or atomically MERGE a scored Arrow batch into the destination Delta table."""
    if sink_mode == "merge":
        ids, outputs = _dedup_last_by_id(ids, outputs)

    out_table = pa.table(
        {
            id_col: pa.array(ids),
            out_col: _numpy_to_delta_arrow_array(outputs),
        }
    )

    sink_path = Path(sink_uri)
    table_exists = (
        (sink_path / "_delta_log").exists()
        if not str(sink_uri).startswith(("s3://", "abfss://", "gs://"))
        else True
    )

    if not table_exists or sink_mode == "append":
        mode: Literal["error", "append"] = "append" if table_exists else "error"
        write_deltalake(
            str(sink_uri),
            out_table,
            mode=mode,
            storage_options=storage_options,
        )
        return

    dt_sink = DeltaTable(str(sink_uri), storage_options=storage_options)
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


def _project_for_filter(rb: pa.RecordBatch, columns: Sequence[str]) -> pa.RecordBatch:
    """Select required columns and cast Arrow view types so pyarrow.compute.filter never fails."""
    arrays: list[pa.Array] = []
    names: list[str] = []
    for name in columns:
        col = rb.column(name)
        if pa.types.is_string_view(col.type):
            col = pc.cast(col, pa.string())
        elif pa.types.is_binary_view(col.type):
            col = pc.cast(col, pa.binary())
        arrays.append(col)
        names.append(name)
    return pa.RecordBatch.from_arrays(arrays, names=names)


class DeltaVRAMStream:
    """
    Zero-JVM Delta Lake -> Pinned Host Ring Buffer -> GPU VRAM -> Delta Sink engine.

    Use as a context manager (`with DeltaVRAMStream(...) as stream:`) to reuse pinned
    host and VRAM ring allocations across repeated snapshot or CDF polls.
    Automatically falls back to DataFusion on Delta tables using Deletion Vectors or
    Column Mapping when `engine="auto"`.
    """

    def __init__(
        self,
        table_uri: str | Path,
        *,
        feature_col: str,
        feature_dim: int,
        id_col: str = "id",
        batch_size: int = 512,
        in_dtype: torch.dtype = torch.float16,
        host_dtype: torch.dtype | None = None,
        num_slots: int = 3,
        prefetch_batches: int = 3,
        engine: ReadEngine = "auto",
        device: str | torch.device = "cuda:0",
        storage_options: dict[str, str] | None = None,
    ) -> None:
        if engine not in ("auto", "pyarrow", "datafusion"):
            raise ValueError(f"Unsupported engine={engine!r}; expected 'auto', 'pyarrow', or 'datafusion'")
        self.table_uri = str(table_uri)
        self.feature_col = feature_col
        self.feature_dim = int(feature_dim)
        self.id_col = id_col
        self.batch_size = int(batch_size)
        self.in_dtype = in_dtype
        self.host_dtype = host_dtype
        self.num_slots = int(num_slots)
        self.prefetch_batches = int(prefetch_batches)
        self.engine: ReadEngine = engine
        self.device = torch.device(device)
        self.storage_options = storage_options
        self._in_context = False
        self._managed_ring: PinnedVRAMRingBuffer | None = None

    def __enter__(self) -> DeltaVRAMStream:
        self._in_context = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._managed_ring is not None:
            self._managed_ring.close()
            self._managed_ring = None
        self._in_context = False

    def _acquire_ring(self, resolved_host_dtype: torch.dtype):
        """Return reusable pinned ring inside a `with` block, or a scoped ring otherwise."""
        if self._in_context:
            if self._managed_ring is not None and self._managed_ring.host_dtype != resolved_host_dtype:
                self._managed_ring.close()
                self._managed_ring = None
            if self._managed_ring is None:
                self._managed_ring = PinnedVRAMRingBuffer(
                    max_rows=self.batch_size,
                    feature_shape=(self.feature_dim,),
                    dtype=self.in_dtype,
                    host_dtype=resolved_host_dtype,
                    num_slots=self.num_slots,
                    device=self.device,
                )
            return nullcontext(self._managed_ring)

        return PinnedVRAMRingBuffer(
            max_rows=self.batch_size,
            feature_shape=(self.feature_dim,),
            dtype=self.in_dtype,
            host_dtype=resolved_host_dtype,
            num_slots=self.num_slots,
            device=self.device,
        )

    def _open_snapshot_batches(
        self,
        dt: DeltaTable,
        *,
        sort_for_determinism: bool,
    ) -> tuple[Iterator[pa.RecordBatch], pa.Schema, str]:
        """Open snapshot record batches using PyArrow Dataset or DataFusion protocol fallback."""
        cols = [self.id_col, self.feature_col]

        if self.engine in ("auto", "pyarrow"):
            try:
                dataset = dt.to_pyarrow_dataset()
                return (
                    iter(dataset.to_batches(batch_size=self.batch_size, columns=cols)),
                    dataset.schema,
                    "pyarrow_dataset",
                )
            except DeltaProtocolError:
                if self.engine == "pyarrow":
                    raise

        tbl = _normalize_arrow_table(
            dt.to_pyarrow_table(columns=cols, engine="datafusion")
        )
        if sort_for_determinism and tbl.num_rows > 1:
            tbl = tbl.sort_by(self.id_col)
        return (
            iter(tbl.to_batches(max_chunksize=self.batch_size)),
            tbl.schema,
            "datafusion",
        )

    def stream_snapshot(
        self,
        consumer_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        out_shape: tuple[int, ...],
        out_dtype: torch.dtype | None = None,
        sink_uri: str | Path | None = None,
        out_col: str = "embedding_out",
        sink_mode: Literal["append", "merge"] = "merge",
        commit_every_rows: int | None = None,
        version: int | None = None,
        checkpoint_path: str | Path | None = None,
        on_batch_committed: Callable[[int, int], None] | None = None,
    ) -> StreamRunStats:
        """
        Stream a pinned Delta table version through GPU VRAM into an optional Delta sink.

        Pass `commit_every_rows` (e.g., `65_536`) to coalesce multiple GPU batches into
        fewer Delta commits and avoid Parquet write amplification on large tables.
        """
        t0 = time.perf_counter()
        ckpt_store = CheckpointStore(checkpoint_path) if checkpoint_path else None
        existing = ckpt_store.load() if ckpt_store else None

        resume_offset = 0
        pinned_version = version
        if existing is not None and existing.mode == "snapshot":
            pinned_version = existing.delta_version if pinned_version is None else pinned_version
            if pinned_version == existing.delta_version:
                resume_offset = existing.rows_committed

        dt = DeltaTable(
            self.table_uri,
            version=pinned_version,
            storage_options=self.storage_options,
        )
        resolved_version = dt.version()

        raw_batches, schema, read_engine = self._open_snapshot_batches(
            dt,
            sort_for_determinism=(ckpt_store is not None),
        )
        resolved_host_dtype = self.host_dtype or _arrow_feature_torch_dtype(
            schema.field(self.feature_col).type
        )

        skipped_rows = 0

        def _raw_producer() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            nonlocal skipped_rows
            seen = 0
            for rb in raw_batches:
                for chunk in _slice_record_batch(rb, self.batch_size):
                    n = chunk.num_rows
                    if seen + n <= resume_offset:
                        seen += n
                        skipped_rows += n
                        continue
                    if seen < resume_offset:
                        trim = resume_offset - seen
                        chunk = chunk.slice(trim, n - trim)
                        seen += trim
                        skipped_rows += trim
                        n = chunk.num_rows
                    seen += n

                    ids_np = chunk.column(self.id_col).to_numpy(zero_copy_only=False)
                    feat_np = arrow_vector_column_to_numpy(
                        chunk.column(self.feature_col),
                        self.feature_dim,
                    )
                    yield ids_np, feat_np

        pending_meta: deque[tuple[np.ndarray, int]] = deque()

        def _feature_producer() -> Iterator[np.ndarray]:
            stream_src = (
                _prefetch_iter(_raw_producer(), maxsize=self.prefetch_batches)
                if self.prefetch_batches > 0
                else _raw_producer()
            )
            for ids_np, feat_np in stream_src:
                pending_meta.append((ids_np, len(ids_np)))
                yield feat_np

        batches_committed = 0
        rows_committed = resume_offset
        buf_ids: list[np.ndarray] = []
        buf_outs: list[np.ndarray] = []
        buf_rows = 0
        flush_threshold = commit_every_rows if commit_every_rows is not None else 1

        def _flush_buffer() -> None:
            nonlocal batches_committed, rows_committed, buf_rows
            if buf_rows == 0:
                return
            if sink_uri is not None:
                merged_ids = buf_ids[0] if len(buf_ids) == 1 else np.concatenate(buf_ids, axis=0)
                merged_outs = buf_outs[0] if len(buf_outs) == 1 else np.concatenate(buf_outs, axis=0)
                _write_sink_batch(
                    sink_uri=sink_uri,
                    id_col=self.id_col,
                    out_col=out_col,
                    ids=merged_ids,
                    outputs=merged_outs,
                    sink_mode=sink_mode,
                    storage_options=self.storage_options,
                )
            batches_committed += 1
            rows_committed += buf_rows
            buf_ids.clear()
            buf_outs.clear()
            buf_rows = 0
            if ckpt_store is not None:
                ckpt_store.save(
                    mode="snapshot",
                    table_uri=self.table_uri,
                    delta_version=resolved_version,
                    rows_committed=rows_committed,
                )
            if on_batch_committed is not None:
                on_batch_committed(batches_committed, rows_committed)

        need_copy = sink_uri is not None
        with self._acquire_ring(resolved_host_dtype) as ring:
            for out_np in ring.stream_to_host(
                _feature_producer(),
                consumer_fn,
                out_shape=out_shape,
                out_dtype=out_dtype,
                copy_output=need_copy,
            ):
                ids_np, n_rows = pending_meta.popleft()
                if sink_uri is not None:
                    buf_ids.append(ids_np)
                    buf_outs.append(out_np)
                buf_rows += n_rows
                if buf_rows >= flush_threshold:
                    _flush_buffer()

            _flush_buffer()

        wall_ms = (time.perf_counter() - t0) * 1e3
        return StreamRunStats(
            mode="snapshot",
            start_version=resolved_version,
            end_version=resolved_version,
            batches_committed=batches_committed,
            rows_committed=rows_committed - resume_offset,
            skipped_rows=skipped_rows,
            wall_ms=round(wall_ms, 3),
            read_engine=read_engine,
        )

    def stream_cdf(
        self,
        consumer_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        out_shape: tuple[int, ...],
        out_dtype: torch.dtype | None = None,
        sink_uri: str | Path | None = None,
        out_col: str = "embedding_out",
        sink_mode: Literal["append", "merge"] = "merge",
        commit_every_rows: int = 65_536,
        starting_version: int | None = None,
        ending_version: int | None = None,
        include_change_types: Sequence[str] = ("insert", "update_postimage"),
        checkpoint_path: str | Path | None = None,
    ) -> StreamRunStats:
        """
        Incrementally stream Delta Change Data Feed (`load_cdf`) into GPU VRAM.

        Buffers GPU outputs up to `commit_every_rows` before executing atomic Delta `MERGE`
        to avoid per-microbatch Parquet write amplification.
        """
        t0 = time.perf_counter()
        ckpt_store = CheckpointStore(checkpoint_path) if checkpoint_path else None
        existing = ckpt_store.load() if ckpt_store else None

        dt = DeltaTable(self.table_uri, storage_options=self.storage_options)
        latest_version = dt.version()

        if starting_version is not None:
            start_v = int(starting_version)
        elif existing is not None and existing.mode == "cdf" and existing.cdf_next_version is not None:
            start_v = existing.cdf_next_version
        else:
            start_v = 0

        end_v = latest_version if ending_version is None else min(int(ending_version), latest_version)

        if start_v > end_v:
            wall_ms = (time.perf_counter() - t0) * 1e3
            return StreamRunStats(
                mode="cdf",
                start_version=start_v,
                end_version=end_v,
                batches_committed=0,
                rows_committed=0,
                skipped_rows=0,
                wall_ms=round(wall_ms, 3),
                read_engine="datafusion_cdf",
            )

        cdf_stream = dt.load_cdf(
            starting_version=start_v,
            ending_version=end_v,
            columns=[self.id_col, self.feature_col, "_change_type"],
        )
        pa_reader = pa.RecordBatchReader.from_stream(cdf_stream)
        resolved_host_dtype = self.host_dtype or _arrow_feature_torch_dtype(
            pa_reader.schema.field(self.feature_col).type
        )
        allowed_types = pa.array(list(include_change_types), type=pa.string())

        skipped_rows = 0

        def _raw_cdf_producer() -> Iterator[tuple[np.ndarray, np.ndarray]]:
            nonlocal skipped_rows
            for rb in pa_reader:
                if "_change_type" not in rb.schema.names:
                    raise RuntimeError(
                        f"CDF batch missing '_change_type' column; got schema {rb.schema.names}"
                    )
                if rb.num_rows == 0:
                    continue
                change_col = pc.cast(rb.column("_change_type"), pa.string())
                mask = pc.is_in(change_col, value_set=allowed_types)
                projected = _project_for_filter(rb, [self.id_col, self.feature_col])
                filtered = projected.filter(mask)
                skipped_rows += rb.num_rows - filtered.num_rows

                if filtered.num_rows == 0:
                    continue

                for chunk in _slice_record_batch(filtered, self.batch_size):
                    ids_np = chunk.column(self.id_col).to_numpy(zero_copy_only=False)
                    feat_np = arrow_vector_column_to_numpy(
                        chunk.column(self.feature_col),
                        self.feature_dim,
                    )
                    yield ids_np, feat_np

        pending_meta: deque[tuple[np.ndarray, int]] = deque()

        def _cdf_producer() -> Iterator[np.ndarray]:
            stream_src = (
                _prefetch_iter(_raw_cdf_producer(), maxsize=self.prefetch_batches)
                if self.prefetch_batches > 0
                else _raw_cdf_producer()
            )
            for ids_np, feat_np in stream_src:
                pending_meta.append((ids_np, len(ids_np)))
                yield feat_np

        batches_committed = 0
        rows_committed = 0
        prior_total = existing.rows_committed if (existing and existing.mode == "cdf") else 0

        buf_ids: list[np.ndarray] = []
        buf_outs: list[np.ndarray] = []
        buf_rows = 0
        flush_threshold = max(1, int(commit_every_rows))

        def _flush_cdf_buffer() -> None:
            nonlocal batches_committed, rows_committed, buf_rows
            if buf_rows == 0:
                return
            if sink_uri is not None:
                merged_ids = buf_ids[0] if len(buf_ids) == 1 else np.concatenate(buf_ids, axis=0)
                merged_outs = buf_outs[0] if len(buf_outs) == 1 else np.concatenate(buf_outs, axis=0)
                _write_sink_batch(
                    sink_uri=sink_uri,
                    id_col=self.id_col,
                    out_col=out_col,
                    ids=merged_ids,
                    outputs=merged_outs,
                    sink_mode=sink_mode,
                    storage_options=self.storage_options,
                )
            batches_committed += 1
            rows_committed += buf_rows
            buf_ids.clear()
            buf_outs.clear()
            buf_rows = 0

        need_copy = sink_uri is not None
        with self._acquire_ring(resolved_host_dtype) as ring:
            for out_np in ring.stream_to_host(
                _cdf_producer(),
                consumer_fn,
                out_shape=out_shape,
                out_dtype=out_dtype,
                copy_output=need_copy,
            ):
                ids_np, n_rows = pending_meta.popleft()
                if sink_uri is not None:
                    buf_ids.append(ids_np)
                    buf_outs.append(out_np)
                buf_rows += n_rows
                if buf_rows >= flush_threshold:
                    _flush_cdf_buffer()

            _flush_cdf_buffer()

        if ckpt_store is not None:
            ckpt_store.save(
                mode="cdf",
                table_uri=self.table_uri,
                delta_version=end_v,
                rows_committed=prior_total + rows_committed,
                cdf_next_version=end_v + 1,
            )

        wall_ms = (time.perf_counter() - t0) * 1e3
        return StreamRunStats(
            mode="cdf",
            start_version=start_v,
            end_version=end_v,
            batches_committed=batches_committed,
            rows_committed=rows_committed,
            skipped_rows=skipped_rows,
            wall_ms=round(wall_ms, 3),
            read_engine="datafusion_cdf",
        )
