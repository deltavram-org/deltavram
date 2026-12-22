"""Pre-allocated Pinned Host + VRAM Ring Buffer with overlapped dual CUDA streams."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class PipelineStats:
    batches: int
    rows: int
    bytes_h2d: int
    wall_ms: float
    effective_gb_s: float


class PinnedVRAMRingBuffer:
    """
    K-slot page-locked host ring buffer paired with matching GPU VRAM slots.

    Overlaps Host-to-Device PCIe DMA on `copy_stream` with GPU model execution on
    `compute_stream` using per-slot `torch.cuda.Event` barriers. When `host_dtype`
    differs from `dtype` (e.g., FP32 Parquet -> FP16 GPU model), host staging performs
    a raw `memcpy` and dtype casting happens on-GPU inside `compute_stream`.
    """

    def __init__(
        self,
        max_rows: int,
        feature_shape: tuple[int, ...],
        dtype: torch.dtype = torch.float16,
        host_dtype: torch.dtype | None = None,
        num_slots: int = 2,
        device: str | torch.device = "cuda:0",
    ) -> None:
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2 for stream overlap, got {num_slots}")
        if max_rows < 1:
            raise ValueError(f"max_rows must be >= 1, got {max_rows}")
        if not torch.cuda.is_available():
            raise RuntimeError("PinnedVRAMRingBuffer requires a CUDA-capable GPU")

        self.max_rows = int(max_rows)
        self.feature_shape = tuple(int(d) for d in feature_shape)
        self.dtype = dtype
        self.host_dtype = host_dtype or dtype
        self.num_slots = int(num_slots)
        self.device = torch.device(device)
        self._closed = False

        slot_shape = (self.max_rows, *self.feature_shape)
        self.host_in: list[torch.Tensor] = [
            torch.empty(slot_shape, dtype=self.host_dtype, pin_memory=True)
            for _ in range(self.num_slots)
        ]
        self.vram_in: list[torch.Tensor] = [
            torch.empty(slot_shape, dtype=self.host_dtype, device=self.device)
            for _ in range(self.num_slots)
        ]
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.compute_stream = torch.cuda.Stream(device=self.device)
        self.h2d_done = [torch.cuda.Event() for _ in range(self.num_slots)]
        self.compute_done = [torch.cuda.Event() for _ in range(self.num_slots)]

    def __enter__(self) -> PinnedVRAMRingBuffer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Synchronize streams and release pre-allocated pinned host and VRAM slots."""
        if self._closed:
            return
        self.copy_stream.synchronize()
        self.compute_stream.synchronize()
        self.host_in.clear()
        self.vram_in.clear()
        self._closed = True

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("PinnedVRAMRingBuffer is closed")

    def _validate_batch(
        self, batch: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray | torch.Tensor, int]:
        if isinstance(batch, np.ndarray):
            src: np.ndarray | torch.Tensor = batch
        elif isinstance(batch, torch.Tensor):
            if batch.is_cuda:
                raise ValueError("Expected CPU tensor or NumPy array for host staging")
            src = batch.contiguous()
        else:
            raise TypeError(f"Unsupported batch type: {type(batch).__name__}")

        if src.ndim != 1 + len(self.feature_shape):
            raise ValueError(
                f"Expected batch ndim={1 + len(self.feature_shape)}, got shape {tuple(src.shape)}"
            )
        n_rows = int(src.shape[0])
        if n_rows > self.max_rows:
            raise ValueError(f"Batch rows ({n_rows}) exceed ring max_rows ({self.max_rows})")
        if tuple(src.shape[1:]) != self.feature_shape:
            raise ValueError(
                f"Batch feature shape {tuple(src.shape[1:])} != expected {self.feature_shape}"
            )
        return src, n_rows

    def _stage_into_slot(
        self, slot: int, src: np.ndarray | torch.Tensor, n_rows: int
    ) -> None:
        """Copy validated CPU batch into the writable pinned host slot via raw memcpy when dtypes match."""
        if isinstance(src, np.ndarray):
            if self.host_dtype != torch.bfloat16:
                self.host_in[slot][:n_rows].numpy()[...] = src
            else:
                arr = (
                    src
                    if (src.flags["C_CONTIGUOUS"] and src.flags["WRITEABLE"])
                    else np.array(src, copy=True)
                )
                self.host_in[slot][:n_rows].copy_(torch.from_numpy(arr))
        else:
            self.host_in[slot][:n_rows].copy_(src)

    def _prepare_gpu_input(self, slot: int, n_rows: int) -> torch.Tensor:
        """Return VRAM slice cast on-GPU to `self.dtype` if `host_dtype != dtype`."""
        x = self.vram_in[slot][:n_rows]
        if self.host_dtype != self.dtype:
            return x.to(self.dtype)
        return x

    def run(
        self,
        batches: Iterable[np.ndarray | torch.Tensor],
        consumer_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[list[torch.Tensor], PipelineStats]:
        """
        Stream CPU batches through pinned H2D DMA into `consumer_fn(vram_slice)`
        with overlapped `copy_stream` and `compute_stream`, returning GPU outputs
        safe to access on the caller's default stream.
        """
        self._check_open()
        outputs: list[torch.Tensor] = []
        ready_for_compute: deque[tuple[int, int]] = deque()
        slot_h2d_used = [False] * self.num_slots
        slot_comp_used = [False] * self.num_slots

        total_batches = 0
        total_rows = 0
        total_bytes = 0
        elem_size = torch.empty((), dtype=self.host_dtype).element_size()
        row_elems = int(np.prod(self.feature_shape)) if self.feature_shape else 1

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        for batch in batches:
            src, n_rows = self._validate_batch(batch)
            if n_rows == 0:
                continue

            slot = total_batches % self.num_slots
            if slot_h2d_used[slot]:
                self.h2d_done[slot].synchronize()

            self._stage_into_slot(slot, src, n_rows)
            total_batches += 1
            total_rows += n_rows
            total_bytes += n_rows * row_elems * elem_size

            with torch.cuda.stream(self.copy_stream):
                if slot_comp_used[slot]:
                    self.copy_stream.wait_event(self.compute_done[slot])
                self.vram_in[slot][:n_rows].copy_(self.host_in[slot][:n_rows], non_blocking=True)
                self.h2d_done[slot].record(self.copy_stream)
                slot_h2d_used[slot] = True

            ready_for_compute.append((slot, n_rows))

            if len(ready_for_compute) >= 2:
                cs, cn = ready_for_compute.popleft()
                with torch.cuda.stream(self.compute_stream):
                    self.compute_stream.wait_event(self.h2d_done[cs])
                    out = consumer_fn(self._prepare_gpu_input(cs, cn))
                    self.compute_done[cs].record(self.compute_stream)
                    slot_comp_used[cs] = True
                outputs.append(out)

        while ready_for_compute:
            cs, cn = ready_for_compute.popleft()
            with torch.cuda.stream(self.compute_stream):
                self.compute_stream.wait_event(self.h2d_done[cs])
                out = consumer_fn(self._prepare_gpu_input(cs, cn))
                self.compute_done[cs].record(self.compute_stream)
                slot_comp_used[cs] = True
            outputs.append(out)

        caller_stream = torch.cuda.current_stream(self.device)
        caller_stream.wait_stream(self.compute_stream)
        torch.cuda.synchronize(self.device)
        wall_ms = (time.perf_counter() - t0) * 1e3
        gb_s = (total_bytes / 1e9) / (wall_ms / 1e3) if wall_ms > 0 else 0.0

        stats = PipelineStats(
            batches=total_batches,
            rows=total_rows,
            bytes_h2d=total_bytes,
            wall_ms=round(wall_ms, 3),
            effective_gb_s=round(gb_s, 3),
        )
        return outputs, stats

    def stream_to_host(
        self,
        batches: Iterable[np.ndarray | torch.Tensor],
        consumer_fn: Callable[[torch.Tensor], torch.Tensor],
        out_shape: tuple[int, ...],
        out_dtype: torch.dtype | None = None,
        copy_output: bool = True,
    ) -> Iterator[np.ndarray]:
        """
        Constant-VRAM streaming generator (O(num_slots) VRAM regardless of stream length).

        Uses pinned output slots for async D2H return and yields outputs in exact FIFO
        batch order. Recommend `num_slots=3` (triple buffering) for full CPU/H2D/Compute overlap.
        """
        self._check_open()
        resolved_out_dtype = out_dtype or self.dtype
        out_slot_shape = (self.max_rows, *tuple(int(d) for d in out_shape))
        host_out: list[torch.Tensor] = [
            torch.empty(out_slot_shape, dtype=resolved_out_dtype, pin_memory=True)
            for _ in range(self.num_slots)
        ]

        ready_for_compute: deque[tuple[int, int]] = deque()
        ready_for_yield: deque[tuple[int, int]] = deque()
        slot_h2d_used = [False] * self.num_slots
        slot_comp_used = [False] * self.num_slots
        active_batches = 0

        try:
            for batch in batches:
                src, n_rows = self._validate_batch(batch)
                if n_rows == 0:
                    continue

                slot = active_batches % self.num_slots

                if ready_for_yield and ready_for_yield[0][0] == slot:
                    ys, yn = ready_for_yield.popleft()
                    self.compute_done[ys].synchronize()
                    arr = host_out[ys][:yn].numpy()
                    yield arr.copy() if copy_output else arr
                elif slot_h2d_used[slot]:
                    self.h2d_done[slot].synchronize()

                self._stage_into_slot(slot, src, n_rows)
                active_batches += 1

                with torch.cuda.stream(self.copy_stream):
                    if slot_comp_used[slot]:
                        self.copy_stream.wait_event(self.compute_done[slot])
                    self.vram_in[slot][:n_rows].copy_(self.host_in[slot][:n_rows], non_blocking=True)
                    self.h2d_done[slot].record(self.copy_stream)
                    slot_h2d_used[slot] = True

                ready_for_compute.append((slot, n_rows))

                if len(ready_for_compute) >= 2:
                    cs, cn = ready_for_compute.popleft()
                    with torch.cuda.stream(self.compute_stream):
                        self.compute_stream.wait_event(self.h2d_done[cs])
                        out_gpu = consumer_fn(self._prepare_gpu_input(cs, cn))
                        expected = (cn, *out_shape)
                        if tuple(out_gpu.shape) != expected:
                            raise ValueError(
                                f"consumer_fn returned shape {tuple(out_gpu.shape)}, expected {expected}"
                            )
                        host_out[cs][:cn].copy_(out_gpu, non_blocking=True)
                        del out_gpu
                        self.compute_done[cs].record(self.compute_stream)
                        slot_comp_used[cs] = True
                    ready_for_yield.append((cs, cn))

            while ready_for_compute:
                cs, cn = ready_for_compute.popleft()
                with torch.cuda.stream(self.compute_stream):
                    self.compute_stream.wait_event(self.h2d_done[cs])
                    out_gpu = consumer_fn(self._prepare_gpu_input(cs, cn))
                    expected = (cn, *out_shape)
                    if tuple(out_gpu.shape) != expected:
                        raise ValueError(
                            f"consumer_fn returned shape {tuple(out_gpu.shape)}, expected {expected}"
                        )
                    host_out[cs][:cn].copy_(out_gpu, non_blocking=True)
                    del out_gpu
                    self.compute_done[cs].record(self.compute_stream)
                    slot_comp_used[cs] = True
                ready_for_yield.append((cs, cn))

            while ready_for_yield:
                ys, yn = ready_for_yield.popleft()
                self.compute_done[ys].synchronize()
                arr = host_out[ys][:yn].numpy()
                yield arr.copy() if copy_output else arr
        finally:
            self.copy_stream.synchronize()
            self.compute_stream.synchronize()
            host_out.clear()
