# Changelog

All notable changes to `deltavram` are documented here.

## [0.1.0] - 2026-12-22

### Added
- **Pinned Host + VRAM Ring Buffer (`PinnedVRAMRingBuffer`):** K-slot page-locked host and GPU ring buffer overlapping H2D PCIe DMA (`copy_stream`) with GPU execution (`compute_stream`) via per-slot `torch.cuda.Event` barriers, on-GPU dtype casting (`host_dtype -> dtype`), and constant-VRAM `stream_to_host()` streaming.
- **Zero-JVM Delta Snapshot & CDF Engine (`DeltaVRAMStream`):** Streams Delta Lake tables via Rust `deltalake` + Arrow with background prefetching, buffered commits (`commit_every_rows`), atomic `DeltaTable.merge()` sinks, Change Data Feed (`load_cdf`) filtering, and crash-safe atomic checkpointing (`CheckpointStore`).
- **PyTorch & DLPack DataLoader (`DeltaVRAMLoader`):** Overlapped GPU batch iterator (`VRAMBatch`) implementing zero-copy `__dlpack__` / `__dlpack_device__`, deterministic multi-rank DDP sharding (`rank`, `world_size`, `drop_last`, `set_epoch`), and proactive + reactive CUDA OOM micro-batch recovery (`step_with_oom_guard`).
- **Delta Protocol Hardening:** Automatic fallback from `pyarrow_dataset` to `datafusion` on `DeltaProtocolError` for tables using Deletion Vectors or Column Mapping (`engine="auto"`).
- **Hardware Probe & Energy Telemetry:** Empirical 2-process CUDA IPC probe (`probe_hardware`) and `TelemetryTracker` / `GPUPowerSampler` (`pynvml` with `nvidia-smi` fallback) emitting Bronze JSONL records.
- **Viability Benchmark (`benchmarks/bench_viability.py`):** Reproducible 3-way comparison against naive `deltalake` and PySpark `mapInArrow`, plus incremental CDF vs. full-table rescore.
