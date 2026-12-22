"""Direct Delta-to-VRAM PyTorch & DLPack DataLoader with DDP sharding and OOM guard."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

import numpy as np
import pyarrow as pa
import torch
from deltalake import DeltaTable
from deltalake.exceptions import DeltaProtocolError

from .delta_stream import (
    ReadEngine,
    _arrow_feature_torch_dtype,
    _normalize_arrow_table,
    _prefetch_iter,
    _slice_record_batch,
    arrow_vector_column_to_numpy,
)

_R = TypeVar("_R")


def _arrow_scalar_torch_dtype(arrow_type: pa.DataType) -> torch.dtype:
    """Map a scalar Arrow column type (e.g., labels/targets) to a PyTorch dtype."""
    if pa.types.is_int64(arrow_type):
        return torch.int64
    if pa.types.is_int32(arrow_type):
        return torch.int32
    if pa.types.is_int16(arrow_type):
        return torch.int16
    if pa.types.is_uint8(arrow_type):
        return torch.uint8
    if pa.types.is_float32(arrow_type):
        return torch.float32
    if pa.types.is_float64(arrow_type):
        return torch.float64
    if pa.types.is_float16(arrow_type):
        return torch.float16
    if pa.types.is_boolean(arrow_type):
        return torch.bool
    raise TypeError(f"Unsupported scalar label Arrow type: {arrow_type}")


def _stage_numpy_into_pinned(dst: torch.Tensor, src: np.ndarray) -> None:
    """Copy a (possibly read-only) Arrow NumPy array into a writable pinned host tensor."""
    if dst.dtype != torch.bfloat16:
        dst.numpy()[...] = src
    else:
        arr = (
            src
            if (src.flags["C_CONTIGUOUS"] and src.flags["WRITEABLE"])
            else np.array(src, copy=True)
        )
        dst.copy_(torch.from_numpy(arr))


class _TableBatchFragment:
    """Adapts a DataFusion-materialized Arrow RecordBatch to the PyArrow fragment interface."""

    def __init__(self, rb: pa.RecordBatch, index: int) -> None:
        self._rb = rb
        self.path = f"datafusion_chunk_{index:06d}"

    def count_rows(self) -> int:
        return int(self._rb.num_rows)

    def to_batches(self, batch_size: int, columns: list[str]) -> Iterator[pa.RecordBatch]:
        proj = pa.RecordBatch.from_arrays(
            [self._rb.column(c) for c in columns],
            names=columns,
        )
        yield from _slice_record_batch(proj, batch_size)


@dataclass(frozen=True)
class VRAMBatch:
    """
    A GPU-resident batch yielded by `DeltaVRAMLoader`.

    Implements the Python Array API DLPack protocol (`__dlpack__`, `__dlpack_device__`)
    so `torch.from_dlpack(batch)` or external GPU frameworks consume `features` with zero copy.
    """

    features: torch.Tensor
    labels: torch.Tensor | None = None
    ids: np.ndarray | None = None

    @property
    def batch_size(self) -> int:
        return int(self.features.shape[0])

    def slice(self, start: int, end: int) -> VRAMBatch:
        """Zero-copy GPU view slice used by micro-batch OOM splitting."""
        return VRAMBatch(
            features=self.features[start:end],
            labels=None if self.labels is None else self.labels[start:end],
            ids=None if self.ids is None else self.ids[start:end],
        )

    def __dlpack__(self, **kwargs: Any) -> Any:
        return self.features.__dlpack__(**kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.features.__dlpack_device__()


@dataclass
class OOMGuardStats:
    initial_batch_size: int
    effective_batch_size: int
    proactive_reductions: int = 0
    oom_events: int = 0
    microbatches_executed: int = 0


class DeltaVRAMLoader:
    """
    Zero-JVM, pinned-memory PyTorch & DLPack DataLoader directly over Delta Lake tables.

    Overlaps Parquet decoding (background thread) and PCIe H2D DMA (`copy_stream`) with
    the caller's GPU training or calibration loop on the active CUDA stream. Automatically
    falls back to DataFusion when reading Delta tables with Deletion Vectors or Column Mapping.
    """

    def __init__(
        self,
        table_uri: str | Path,
        *,
        feature_col: str,
        feature_dim: int,
        label_col: str | None = None,
        id_col: str | None = None,
        batch_size: int = 512,
        min_batch_size: int = 1,
        dtype: torch.dtype = torch.float16,
        host_dtype: torch.dtype | None = None,
        label_dtype: torch.dtype | None = None,
        num_slots: int = 3,
        prefetch_batches: int = 3,
        version: int | None = None,
        engine: ReadEngine = "auto",
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = False,
        shuffle: bool = False,
        seed: int = 42,
        clone_output: bool = False,
        max_vram_fraction: float = 0.25,
        max_vram_bytes: int | None = None,
        device: str | torch.device = "cuda:0",
        storage_options: dict[str, str] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if min_batch_size < 1 or min_batch_size > batch_size:
            raise ValueError(f"min_batch_size must be in [1, {batch_size}], got {min_batch_size}")
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for H2D overlap, got {num_slots}")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid DDP rank/world_size: rank={rank}, world_size={world_size}")
        if not (0.0 < max_vram_fraction <= 0.9):
            raise ValueError(f"max_vram_fraction must be in (0, 0.9], got {max_vram_fraction}")
        if engine not in ("auto", "pyarrow", "datafusion"):
            raise ValueError(f"Unsupported engine={engine!r}; expected 'auto', 'pyarrow', or 'datafusion'")
        if not torch.cuda.is_available():
            raise RuntimeError("DeltaVRAMLoader requires a CUDA-capable GPU")

        self.table_uri = str(table_uri)
        self.feature_col = feature_col
        self.feature_dim = int(feature_dim)
        self.label_col = label_col
        self.id_col = id_col
        self.initial_batch_size = int(batch_size)
        self.min_batch_size = int(min_batch_size)
        self.dtype = dtype
        self.num_slots = int(num_slots)
        self.prefetch_batches = int(prefetch_batches)
        self.engine: ReadEngine = engine
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.clone_output = bool(clone_output)
        self.device = torch.device(device)
        self.storage_options = storage_options
        self.epoch = 0
        self._closed = False

        # Pin to one immutable Delta snapshot so all DDP ranks & epochs see identical metadata
        self._dt = DeltaTable(
            self.table_uri,
            version=version,
            storage_options=self.storage_options,
        )
        self.delta_version: int = self._dt.version()

        req_cols = [self.feature_col]
        if self.label_col is not None and self.label_col not in req_cols:
            req_cols.append(self.label_col)
        if self.id_col is not None and self.id_col not in req_cols:
            req_cols.append(self.id_col)

        self._dataset: Any = None
        self._df_table: pa.Table | None = None
        schema: pa.Schema
        self.read_engine: str

        use_datafusion = self.engine == "datafusion"
        if not use_datafusion:
            try:
                self._dataset = self._dt.to_pyarrow_dataset()
                schema = self._dataset.schema
                self.read_engine = "pyarrow_dataset"
            except DeltaProtocolError:
                if self.engine == "pyarrow":
                    raise
                use_datafusion = True

        if use_datafusion:
            tbl = _normalize_arrow_table(
                self._dt.to_pyarrow_table(columns=req_cols, engine="datafusion")
            )
            # Guarantee deterministic row order across multi-process DDP ranks
            if self.id_col is not None and tbl.num_rows > 1:
                tbl = tbl.sort_by(self.id_col)
            self._df_table = tbl
            schema = tbl.schema
            self.read_engine = "datafusion"

        self.host_dtype: torch.dtype = host_dtype or _arrow_feature_torch_dtype(
            schema.field(self.feature_col).type
        )
        self.label_host_dtype: torch.dtype | None = None
        self.label_dtype: torch.dtype | None = label_dtype
        if self.label_col is not None:
            self.label_host_dtype = _arrow_scalar_torch_dtype(
                schema.field(self.label_col).type
            )
            if self.label_dtype is None:
                self.label_dtype = self.label_host_dtype

        # Proactive VRAM budget guard before allocating pinned/VRAM slots
        free_b, _ = torch.cuda.mem_get_info(self.device)
        vram_budget = (
            int(max_vram_bytes)
            if max_vram_bytes is not None
            else int(free_b * max_vram_fraction)
        )
        feat_elem_bytes = torch.empty((), dtype=self.host_dtype).element_size()
        row_bytes = self.feature_dim * feat_elem_bytes
        if self.label_host_dtype is not None:
            row_bytes += torch.empty((), dtype=self.label_host_dtype).element_size()

        resolved_bs = self.initial_batch_size
        proactive_reductions = 0
        while resolved_bs > self.min_batch_size:
            est_ring_vram = self.num_slots * resolved_bs * row_bytes
            if est_ring_vram <= vram_budget:
                break
            resolved_bs = max(self.min_batch_size, resolved_bs // 2)
            proactive_reductions += 1

        self.max_rows: int = resolved_bs
        self.effective_batch_size: int = resolved_bs
        self.oom_stats = OOMGuardStats(
            initial_batch_size=self.initial_batch_size,
            effective_batch_size=resolved_bs,
            proactive_reductions=proactive_reductions,
        )

        # Pre-allocate reusable K-slot pinned host & VRAM buffers
        self._host_feat: list[torch.Tensor] = [
            torch.empty((self.max_rows, self.feature_dim), dtype=self.host_dtype, pin_memory=True)
            for _ in range(self.num_slots)
        ]
        self._vram_feat: list[torch.Tensor] = [
            torch.empty(
                (self.max_rows, self.feature_dim), dtype=self.host_dtype, device=self.device
            )
            for _ in range(self.num_slots)
        ]

        self._host_label: list[torch.Tensor] | None = None
        self._vram_label: list[torch.Tensor] | None = None
        if self.label_host_dtype is not None:
            self._host_label = [
                torch.empty((self.max_rows,), dtype=self.label_host_dtype, pin_memory=True)
                for _ in range(self.num_slots)
            ]
            self._vram_label = [
                torch.empty((self.max_rows,), dtype=self.label_host_dtype, device=self.device)
                for _ in range(self.num_slots)
            ]

        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._h2d_done = [torch.cuda.Event() for _ in range(self.num_slots)]
        self._compute_done = [torch.cuda.Event() for _ in range(self.num_slots)]

        # Build fragment list (sorted Parquet fragments or DataFusion virtual chunks)
        if self._dataset is not None:
            self._fragments: list[Any] = sorted(
                self._dataset.get_fragments(),
                key=lambda frag: getattr(frag, "path", ""),
            )
        else:
            assert self._df_table is not None
            chunk_rows = max(self.max_rows, 4096)
            self._fragments = [
                _TableBatchFragment(rb, idx)
                for idx, rb in enumerate(self._df_table.to_batches(max_chunksize=chunk_rows))
            ]

        self._frag_counts = [int(frag.count_rows()) for frag in self._fragments]
        self.total_rows: int = sum(self._frag_counts)

    def __enter__(self) -> DeltaVRAMLoader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Synchronize copy stream and release pinned host and GPU VRAM ring slots."""
        if self._closed:
            return
        self._copy_stream.synchronize()
        self._host_feat.clear()
        self._vram_feat.clear()
        if self._host_label is not None:
            self._host_label.clear()
        if self._vram_label is not None:
            self._vram_label.clear()
        self._df_table = None
        self._closed = True

    def set_epoch(self, epoch: int) -> None:
        """Set epoch number for deterministic cross-rank shuffling (mirrors PyTorch DistributedSampler)."""
        self.epoch = int(epoch)

    def _compute_rank_row_range(self) -> tuple[int, int]:
        """Compute disjoint [start, end) row bounds for `self.rank` out of `self.world_size`."""
        if self.total_rows == 0:
            return 0, 0
        if self.drop_last:
            batches_per_rank = self.total_rows // (self.world_size * self.effective_batch_size)
            rows_per_rank = batches_per_rank * self.effective_batch_size
            start = self.rank * rows_per_rank
            return start, start + rows_per_rank

        base = self.total_rows // self.world_size
        rem = self.total_rows % self.world_size
        start = self.rank * base + min(self.rank, rem)
        count = base + (1 if self.rank < rem else 0)
        return start, start + count

    def __len__(self) -> int:
        start, end = self._compute_rank_row_range()
        rank_rows = max(0, end - start)
        if rank_rows == 0:
            return 0
        if self.drop_last:
            return rank_rows // self.effective_batch_size
        return (rank_rows + self.effective_batch_size - 1) // self.effective_batch_size

    def _ordered_fragments(self) -> list[tuple[Any, int]]:
        pairs = list(zip(self._fragments, self._frag_counts))
        if self.shuffle and len(pairs) > 1:
            rng = np.random.default_rng(self.seed + self.epoch)
            order = rng.permutation(len(pairs))
            pairs = [pairs[int(i)] for i in order]
        return pairs

    def _raw_rank_chunks(self) -> Iterator[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]:
        rank_start, rank_end = self._compute_rank_row_range()
        if rank_start >= rank_end:
            return

        cols = [self.feature_col]
        if self.label_col is not None and self.label_col not in cols:
            cols.append(self.label_col)
        if self.id_col is not None and self.id_col not in cols:
            cols.append(self.id_col)

        local_rng = (
            np.random.default_rng(self.seed + self.epoch * 100_003 + self.rank)
            if self.shuffle
            else None
        )

        carry_feat: list[np.ndarray] = []
        carry_label: list[np.ndarray] = []
        carry_ids: list[np.ndarray] = []
        carry_rows = 0

        def _emit_chunk(
            f_arr: np.ndarray,
            l_arr: np.ndarray | None,
            i_arr: np.ndarray | None,
        ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
            if local_rng is not None and len(f_arr) > 1:
                perm = local_rng.permutation(len(f_arr))
                f_arr = f_arr[perm]
                if l_arr is not None:
                    l_arr = l_arr[perm]
                if i_arr is not None:
                    i_arr = i_arr[perm]
            return f_arr, l_arr, i_arr

        cursor = 0
        for frag, frag_rows in self._ordered_fragments():
            frag_start = cursor
            frag_end = cursor + frag_rows
            cursor = frag_end

            if frag_end <= rank_start or frag_start >= rank_end:
                continue

            local_seen = frag_start
            for rb in frag.to_batches(batch_size=self.max_rows, columns=cols):
                rb_start = local_seen
                rb_end = local_seen + rb.num_rows
                local_seen = rb_end

                if rb_end <= rank_start or rb_start >= rank_end:
                    continue

                trim_left = max(0, rank_start - rb_start)
                trim_right = min(rb.num_rows, rank_end - rb_start)
                sliced = rb.slice(trim_left, trim_right - trim_left)

                for sub in _slice_record_batch(sliced, self.max_rows):
                    if sub.num_rows == 0:
                        continue
                    f_np = arrow_vector_column_to_numpy(
                        sub.column(self.feature_col), self.feature_dim
                    )
                    l_np = (
                        sub.column(self.label_col).to_numpy(zero_copy_only=False)
                        if self.label_col is not None
                        else None
                    )
                    i_np = (
                        sub.column(self.id_col).to_numpy(zero_copy_only=False)
                        if self.id_col is not None
                        else None
                    )

                    carry_feat.append(f_np)
                    if l_np is not None:
                        carry_label.append(l_np)
                    if i_np is not None:
                        carry_ids.append(i_np)
                    carry_rows += len(f_np)

                    target_bs = self.effective_batch_size
                    if carry_rows >= target_bs:
                        all_f = carry_feat[0] if len(carry_feat) == 1 else np.concatenate(carry_feat, axis=0)
                        all_l = (
                            None
                            if self.label_col is None
                            else (carry_label[0] if len(carry_label) == 1 else np.concatenate(carry_label, axis=0))
                        )
                        all_i = (
                            None
                            if self.id_col is None
                            else (carry_ids[0] if len(carry_ids) == 1 else np.concatenate(carry_ids, axis=0))
                        )

                        pos = 0
                        total_c = len(all_f)
                        while total_c - pos >= self.effective_batch_size:
                            step = self.effective_batch_size
                            yield _emit_chunk(
                                all_f[pos : pos + step],
                                None if all_l is None else all_l[pos : pos + step],
                                None if all_i is None else all_i[pos : pos + step],
                            )
                            pos += step

                        carry_feat.clear()
                        carry_label.clear()
                        carry_ids.clear()
                        carry_rows = total_c - pos
                        if carry_rows > 0:
                            carry_feat.append(all_f[pos:])
                            if all_l is not None:
                                carry_label.append(all_l[pos:])
                            if all_i is not None:
                                carry_ids.append(all_i[pos:])

        if carry_rows > 0 and not self.drop_last:
            all_f = carry_feat[0] if len(carry_feat) == 1 else np.concatenate(carry_feat, axis=0)
            all_l = (
                None
                if self.label_col is None
                else (carry_label[0] if len(carry_label) == 1 else np.concatenate(carry_label, axis=0))
            )
            all_i = (
                None
                if self.id_col is None
                else (carry_ids[0] if len(carry_ids) == 1 else np.concatenate(carry_ids, axis=0))
            )
            yield _emit_chunk(all_f, all_l, all_i)

    def _build_gpu_batch(
        self,
        slot: int,
        n_rows: int,
        ids_np: np.ndarray | None,
    ) -> VRAMBatch:
        feat = self._vram_feat[slot][:n_rows]
        if self.host_dtype != self.dtype:
            feat = feat.to(self.dtype)
        elif self.clone_output:
            feat = feat.clone()

        lbl: torch.Tensor | None = None
        if self._vram_label is not None:
            lbl = self._vram_label[slot][:n_rows]
            if self.label_dtype is not None and self.label_host_dtype != self.label_dtype:
                lbl = lbl.to(self.label_dtype)
            elif self.clone_output:
                lbl = lbl.clone()

        return VRAMBatch(features=feat, labels=lbl, ids=ids_np)

    def _yield_slot_respecting_oom_cap(
        self,
        slot: int,
        n_rows: int,
        ids_np: np.ndarray | None,
    ) -> Iterator[VRAMBatch]:
        caller_stream = torch.cuda.current_stream(self.device)
        caller_stream.wait_event(self._h2d_done[slot])
        full_batch = self._build_gpu_batch(slot, n_rows, ids_np)

        pos = 0
        while pos < n_rows:
            step = self.effective_batch_size
            end = min(n_rows, pos + step)
            if pos == 0 and end == n_rows:
                yield full_batch
            else:
                yield full_batch.slice(pos, end)
            pos = end

        self._compute_done[slot].record(torch.cuda.current_stream(self.device))

    def __iter__(self) -> Iterator[VRAMBatch]:
        if self._closed:
            raise RuntimeError("DeltaVRAMLoader is closed")

        in_flight: deque[tuple[int, int, np.ndarray | None]] = deque()
        slot_h2d_used = [False] * self.num_slots
        slot_comp_used = [False] * self.num_slots
        queued_idx = 0

        stream_src = (
            _prefetch_iter(self._raw_rank_chunks(), maxsize=self.prefetch_batches)
            if self.prefetch_batches > 0
            else self._raw_rank_chunks()
        )

        try:
            for feat_np, label_np, ids_np in stream_src:
                total_n = len(feat_np)
                pos = 0
                while pos < total_n:
                    step = min(self.max_rows, self.effective_batch_size)
                    end = min(total_n, pos + step)
                    sub_f = feat_np[pos:end]
                    sub_l = None if label_np is None else label_np[pos:end]
                    sub_i = None if ids_np is None else ids_np[pos:end]
                    n_rows = end - pos
                    pos = end

                    slot = queued_idx % self.num_slots

                    if in_flight and in_flight[0][0] == slot:
                        ys, yn, y_ids = in_flight.popleft()
                        yield from self._yield_slot_respecting_oom_cap(ys, yn, y_ids)
                        slot_comp_used[ys] = True

                    if slot_h2d_used[slot]:
                        self._h2d_done[slot].synchronize()

                    _stage_numpy_into_pinned(self._host_feat[slot][:n_rows], sub_f)
                    if sub_l is not None and self._host_label is not None:
                        _stage_numpy_into_pinned(self._host_label[slot][:n_rows], sub_l)

                    with torch.cuda.stream(self._copy_stream):
                        if slot_comp_used[slot]:
                            self._copy_stream.wait_event(self._compute_done[slot])
                        self._vram_feat[slot][:n_rows].copy_(
                            self._host_feat[slot][:n_rows], non_blocking=True
                        )
                        if self._vram_label is not None and self._host_label is not None:
                            self._vram_label[slot][:n_rows].copy_(
                                self._host_label[slot][:n_rows], non_blocking=True
                            )
                        self._h2d_done[slot].record(self._copy_stream)
                        slot_h2d_used[slot] = True

                    in_flight.append((slot, n_rows, sub_i))
                    queued_idx += 1

                    if len(in_flight) >= 2:
                        ys, yn, y_ids = in_flight.popleft()
                        yield from self._yield_slot_respecting_oom_cap(ys, yn, y_ids)
                        slot_comp_used[ys] = True

            while in_flight:
                ys, yn, y_ids = in_flight.popleft()
                yield from self._yield_slot_respecting_oom_cap(ys, yn, y_ids)
                slot_comp_used[ys] = True
        finally:
            self._copy_stream.synchronize()

    def step_with_oom_guard(
        self,
        batch: VRAMBatch,
        step_fn: Callable[[VRAMBatch], _R],
        *,
        min_batch_size: int | None = None,
        shrink_future_batches: bool = True,
    ) -> list[_R]:
        """
        Execute `step_fn(batch)` with automatic CUDA OOM recovery.

        If `torch.cuda.OutOfMemoryError` triggers, clears CUDA cache, recursively splits
        `batch` into half-sized zero-copy GPU micro-batches down to `min_batch_size`, and
        optionally ratchets down `self.effective_batch_size` for future batches.
        """
        floor_bs = self.min_batch_size if min_batch_size is None else max(1, int(min_batch_size))
        results: list[_R] = []
        pending: deque[VRAMBatch] = deque([batch])

        while pending:
            cur = pending.popleft()
            try:
                res = step_fn(cur)
                results.append(res)
                self.oom_stats.microbatches_executed += 1
            except torch.cuda.OutOfMemoryError:
                self.oom_stats.oom_events += 1
                torch.cuda.empty_cache()

                n = cur.batch_size
                if n <= floor_bs:
                    raise

                half = max(floor_bs, n // 2)
                if shrink_future_batches and half < self.effective_batch_size:
                    self.effective_batch_size = half
                    self.oom_stats.effective_batch_size = half

                pending.appendleft(cur.slice(half, n))
                pending.appendleft(cur.slice(0, half))

        return results
