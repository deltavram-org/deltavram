# Changelog

All notable changes to `deltavram` are documented here.

## [0.2.0] - 2026-12-25

### Added
- **Unified Pipeline CLI (`deltavram`):** Config-driven `init-config`, `train`, `score`, and `status [--json]` commands backed by strict `pipeline.yaml` validation and cloud URI / `storage_options` passthrough (`examples/pipeline.yaml`).
- **Cryptographic Model Integrity & Drift Gate:** Atomic `.safetensors` + SHA-256 `manifest.json` pinned to `source_delta_version`, optional `subbit-runtime` `FactorizedBinaryLinear` SVD compression, `train.max_drift_tol` failure gate, and pre-VRAM SHA-256 verification before scoring.
- **Hardened Incremental Scoring & DLQ:** Auto-bootstrap from snapshot v0 into Delta Change Data Feed (`load_cdf`), Arrow `string_view` / `arro3` normalization, NaN/Inf/malformed row quarantine to a lineage-stamped Delta Dead-Letter Queue (`dlq_table`) with strict-fail toggle, multi-dimensional `output_dim > 1` vector outputs, and lineage-stamped atomic `MERGE` (`_deltavram_run_id`, `_source_delta_version`, `_model_sha256`, `_scored_at_utc`).
- **End-to-End Scale Benchmark (`benchmarks/bench_pipeline_e2e.py`):** 200k-row RTX 3050 FP16 vs. `subbit-runtime` benchmark covering `train`, `score_snapshot`, incremental `score_cdf` with NaN DLQ injection, and `subbit-databricks` Medallion ETL.
- **Expanded CPU-CI & Protocol Coverage:** Added CPU-safe tests for Deletion Vectors, Column Mapping (`delta.columnMapping.mode="name"`), `abfss://`/`s3://` `storage_options` propagation, drift-gate rejection, strict non-finite failure, multi-dim outputs, `TelemetryTracker`, and the 3-repo Medallion bridge.

## [0.1.0] - 2026-12-22

### Added
- **Pinned Host + VRAM Ring Buffer (`PinnedVRAMRingBuffer`):** K-slot page-locked host and GPU ring buffer overlapping H2D PCIe DMA (`copy_stream`) with GPU execution (`compute_stream`) via per-slot `torch.cuda.Event` barriers, on-GPU dtype casting (`host_dtype -> dtype`), and constant-VRAM `stream_to_host()` streaming.
- **Zero-JVM Delta Snapshot & CDF Engine (`DeltaVRAMStream`):** Streams Delta Lake tables via Rust `deltalake` + Arrow with background prefetching, buffered commits (`commit_every_rows`), atomic `DeltaTable.merge()` sinks, Change Data Feed (`load_cdf`) filtering, and crash-safe atomic checkpointing (`CheckpointStore`).
- **PyTorch & DLPack DataLoader (`DeltaVRAMLoader`):** Overlapped GPU batch iterator (`VRAMBatch`) implementing zero-copy `__dlpack__` / `__dlpack_device__`, deterministic multi-rank DDP sharding (`rank`, `world_size`, `drop_last`, `set_epoch`), and proactive + reactive CUDA OOM micro-batch recovery (`step_with_oom_guard`).
- **Delta Protocol Hardening:** Automatic fallback from `pyarrow_dataset` to `datafusion` on `DeltaProtocolError` for tables using Deletion Vectors or Column Mapping (`engine="auto"`).
- **Hardware Probe & Energy Telemetry:** Empirical 2-process CUDA IPC probe (`probe_hardware`) and `TelemetryTracker` / `GPUPowerSampler` (`pynvml` with `nvidia-smi` fallback) emitting Bronze JSONL records.
- **Viability Benchmark (`benchmarks/bench_viability.py`):** Reproducible 3-way comparison against naive `deltalake` and PySpark `mapInArrow`, plus incremental CDF vs. full-table rescore.
