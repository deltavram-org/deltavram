"""Hardware-verified tests for Vertical Slice 1 (hardware probe + pinned VRAM ring buffer)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from deltavram import PinnedVRAMRingBuffer, probe_hardware

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@CUDA_REQUIRED
def test_hardware_probe_reports_valid_cuda_device() -> None:
    prof = probe_hardware(check_ipc=True)
    print(f"\n[PROBE] {prof}")
    assert prof.cuda_available is True
    assert prof.vram_total_gb > 0.0
    assert prof.sm_count > 0
    assert prof.recommended_handoff in {"dlpack_in_process", "cuda_ipc_or_dlpack"}


@CUDA_REQUIRED
def test_ring_buffer_numerical_parity_ragged_batches() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    weight = torch.randn(512, 128, device="cuda:0", dtype=torch.float16)

    # Includes ragged final batch (n < max_rows) and single-row batch
    batch_sizes = [256, 256, 100, 1, 173]
    cpu_batches = [rng.standard_normal((n, 512)).astype(np.float16) for n in batch_sizes]

    expected = [torch.from_numpy(b).to("cuda:0") @ weight for b in cpu_batches]

    # 1. Overlapped GPU run()
    with PinnedVRAMRingBuffer(max_rows=256, feature_shape=(512,), dtype=torch.float16, num_slots=2) as ring:
        gpu_outputs, stats = ring.run(cpu_batches, lambda x: x @ weight)

    assert stats.batches == len(batch_sizes)
    assert stats.rows == sum(batch_sizes)
    assert len(gpu_outputs) == len(expected)
    for got, ref in zip(gpu_outputs, expected):
        torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)

    # 2. Constant-VRAM stream_to_host() with triple buffering
    with PinnedVRAMRingBuffer(max_rows=256, feature_shape=(512,), dtype=torch.float16, num_slots=3) as ring:
        host_outputs = list(
            ring.stream_to_host(
                cpu_batches,
                lambda x: x @ weight,
                out_shape=(128,),
                out_dtype=torch.float16,
                copy_output=True,
            )
        )

    assert len(host_outputs) == len(expected)
    for got_np, ref in zip(host_outputs, expected):
        torch.testing.assert_close(
            torch.from_numpy(got_np),
            ref.cpu(),
            rtol=1e-3,
            atol=1e-3,
        )


@CUDA_REQUIRED
def test_ring_buffer_constant_vram_streaming() -> None:
    """Streaming 50 batches through stream_to_host must keep VRAM flat (O(num_slots))."""
    weight = torch.randn(1024, 64, device="cuda:0", dtype=torch.float16)
    batch = np.ones((512, 1024), dtype=np.float16)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    with PinnedVRAMRingBuffer(max_rows=512, feature_shape=(1024,), dtype=torch.float16, num_slots=3) as ring:
        count = 0
        for out in ring.stream_to_host(
            (batch for _ in range(50)),
            lambda x: x @ weight,
            out_shape=(64,),
            out_dtype=torch.float16,
            copy_output=False,
        ):
            assert out.shape == (512, 64)
            count += 1

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    print(f"\n[VRAM] 50 batches (52.4 MB total H2D) peak VRAM allocated: {peak_mb:.2f} MB")
    assert count == 50
    assert peak_mb < 64.0


@CUDA_REQUIRED
def test_ring_buffer_real_overlap_benchmark() -> None:
    """
    Compare pageable synchronous baseline (like v0.1.0) vs. PinnedVRAMRingBuffer
    on balanced 8 MB H2D payloads + 2048x2048 FP16 GEMM compute.
    """
    rows, dim = 2048, 2048  # 8 MB per batch in FP16
    num_batches = 24
    weight = torch.randn(dim, dim, device="cuda:0", dtype=torch.float16)
    cpu_batches = [np.random.randn(rows, dim).astype(np.float16) for _ in range(num_batches)]

    # Stabilize laptop GPU boost clocks before timing
    for i in range(3):
        _ = torch.from_numpy(cpu_batches[i]).to("cuda:0") @ weight
    torch.cuda.synchronize()

    # Baseline: naive pageable NumPy -> GPU -> compute -> per-batch sync (v0.1.0 pattern)
    t0 = time.perf_counter()
    for b in cpu_batches:
        x = torch.from_numpy(b).to("cuda:0", non_blocking=True)
        out = x @ weight
        torch.cuda.synchronize()
        del x, out
    naive_ms = (time.perf_counter() - t0) * 1e3

    # deltavram: triple-buffered pinned ring buffer + overlapped dual streams
    with PinnedVRAMRingBuffer(max_rows=rows, feature_shape=(dim,), dtype=torch.float16, num_slots=3) as ring:
        _, _ = ring.run(cpu_batches[:3], lambda x: x @ weight)
        outputs, stats = ring.run(cpu_batches, lambda x: x @ weight)
        del outputs

    speedup = naive_ms / stats.wall_ms
    print(
        f"\n[BENCH 24x8MB H2D + 2048 GEMM] "
        f"Naive sync: {naive_ms:.2f} ms | deltavram ring: {stats.wall_ms:.2f} ms "
        f"| speedup: {speedup:.2f}x | effective H2D+compute: {stats.effective_gb_s:.2f} GB/s"
    )
    # Physical PCIe sanity bound (catches unsynchronized timing bugs without flaking on WDDM stalls)
    assert 0.5 < stats.effective_gb_s < 32.0
    assert speedup > 1.0
