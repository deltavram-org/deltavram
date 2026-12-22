# deltavram

[![CI](https://github.com/deltavram-org/deltavram/actions/workflows/ci.yml/badge.svg)](https://github.com/deltavram-org/deltavram/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Zero--JVM-00ADD8.svg)](https://delta-io.github.io/delta-rs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/deltavram-org/deltavram/blob/main/LICENSE)

**Zero-JVM direct Delta Lake to GPU VRAM streaming engine and PyTorch/DLPack DataLoader.**

`deltavram` streams Parquet/Delta Lake feature tables straight into GPU VRAM using Rust `deltalake`, Apache Arrow background prefetching, pre-allocated page-locked (pinned) host + VRAM ring buffers, and dual CUDA streams (`copy_stream` + `compute_stream`) synchronized with per-slot `torch.cuda.Event` barriers.

---

## Key Capabilities

- **Zero-JVM Streaming (`DeltaVRAMStream`):** Reads Delta snapshots and Change Data Feed (`load_cdf`) directly into GPU VRAM, coalesces outputs with `commit_every_rows`, commits via atomic `DeltaTable.merge()`, and recovers cleanly from preemption via atomic `CheckpointStore` watermarks.
- **PyTorch & DLPack DataLoader (`DeltaVRAMLoader`):** Yields GPU-resident `VRAMBatch` objects implementing `__dlpack__` / `__dlpack_device__` for zero-copy handoff (`torch.from_dlpack(batch)`), deterministic DDP sharding (`rank`, `world_size`, `drop_last`, `set_epoch`), and proactive + reactive CUDA OOM batch-halving (`step_with_oom_guard`).
- **Constant VRAM Footprint:** Streams arbitrary-length tables in $O(\text{num\_slots})$ GPU memory rather than materializing full Arrow tables in RAM/VRAM.
- **Enterprise Delta Protocol Support:** Uses zero-copy `pyarrow_dataset` by default and automatically falls back to `datafusion` when reading tables with **Deletion Vectors** or **Column Mapping** (`engine="auto"`).
- **Energy & Throughput Telemetry (`TelemetryTracker`):** Samples live GPU wattage via `pynvml` (with `nvidia-smi` fallback) and appends Auto Loader-ready JSONL records (`rows_per_sec`, `peak_vram_mb`, `avg_power_watts`, `rows_per_joule`).

---

## Verified RTX 3050 Benchmarks

Measured locally on an **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB VRAM, CC 8.6, 16 SMs), Windows 11 / WSL2 Ubuntu 24.04, Python 3.12.3, PyTorch 2.15.0 (CUDA 13.2), `deltalake==1.7.0`, `pyarrow==26.0.1`, `pyspark==4.1.4`, `delta-spark==4.4.1` via `python benchmarks/bench_viability.py`.

### 1. Full-Table Delta -> GPU FP16 MLP (`512 -> 1024 -> 128`) + D2H
*Dataset: 50,000 rows x 512-d FP32 (`102.4 MB`), `batch_size=2048`.*

| Engine | Wall Time | Throughput | Peak VRAM | vs. Naive |
|---|---:|---:|---:|---:|
| Naive `deltalake` + PyTorch sync | 278.75 ms | 179,372 rows/s | 17.17 MB | 1.00x |
| `deltavram` (Cold Ring Alloc) | 335.92 ms | 148,844 rows/s | 29.75 MB | 0.83x |
| **`deltavram` (Warm Reusable Ring)** | **170.43 ms** | **293,377 rows/s** | **29.75 MB** | **1.64x** |
| PySpark `mapInArrow` (Warm) | 1,120.31 ms | 44,630 rows/s | — | 6.57x slower than `deltavram` |
| PySpark `mapInArrow` (Cold + JVM) | 27,348.97 ms | 1,828 rows/s | — | 160.47x slower than `deltavram` |

> **Honest note on cold-start:** One-time `cudaHostAlloc` page-locking + stream creation adds ~165 ms on WSL2 (`335.92 ms` cold vs. `170.43 ms` warm). Reuse `with DeltaVRAMStream(...) as stream:` or `DeltaVRAMLoader` across epochs, polls, or multi-GB tables to amortize this to zero.

### 2. Incremental CDF Churn vs. Full Rescore
*1,000 inserts + 200 updates on the 50,000-row table, committed to a Delta sink.*

| Mode | Rows Scored | Wall Time | Speedup |
|---|---:|---:|---:|
| Full Snapshot Rescore (`51,000` rows -> sink) | 51,000 | 485.16 ms | 1.00x |
| **`deltavram` CDF + Atomic `MERGE` (1 commit)** | **1,200** *(200 preimage skipped)* | **250.14 ms** | **1.94x** |

### 3. Constant-VRAM Streaming Verification
- `DeltaVRAMLoader` over 10,000 rows (`10.2 MB`): **`1.05 MB`** peak VRAM allocated.
- `PinnedVRAMRingBuffer.stream_to_host()` over 50 batches (`52.4 MB` H2D): **`11.86 MB`** peak VRAM allocated.

---

## Installation

Requires Linux (or WSL2 Ubuntu) with a CUDA-capable GPU and PyTorch 2.2+.

```bash
# Install directly from GitHub
pip install "git+https://github.com/deltavram-org/deltavram.git"

# Or clone for local development
git clone https://github.com/deltavram-org/deltavram.git
cd deltavram
pip install -e ".[dev,telemetry]"
```

---

## Quickstart

### 1. Direct PyTorch / DLPack Training & Calibration (`DeltaVRAMLoader`)

```python
import torch
from deltavram import DeltaVRAMLoader

with DeltaVRAMLoader(
    "/path/to/delta_table",
    feature_col="features",
    feature_dim=512,
    label_col="label",
    id_col="id",
    batch_size=512,
    dtype=torch.float16,
    rank=0,
    world_size=1,
    shuffle=True,
) as loader:
    for epoch in range(2):
        loader.set_epoch(epoch)
        for batch in loader:
            # Zero-copy DLPack handoff (shares exact GPU pointer)
            x = torch.from_dlpack(batch)
            y = batch.labels
            # Optional automatic CUDA OOM micro-batch recovery:
            loader.step_with_oom_guard(batch, lambda b: model(b.features))
```

### 2. Incremental Delta CDF Streaming + Atomic `MERGE` (`DeltaVRAMStream`)

```python
import torch
from deltavram import DeltaVRAMStream, TelemetryTracker

weight = torch.randn(512, 128, device="cuda:0", dtype=torch.float16)

with DeltaVRAMStream(
    "/path/to/bronze_delta",
    feature_col="features",
    feature_dim=512,
    id_col="id",
    batch_size=2048,
) as stream:
    with TelemetryTracker(
        mode="cdf",
        table_uri="/path/to/bronze_delta",
        jsonl_path="telemetry/deltavram_runs.jsonl",
    ) as tracker:
        stats = stream.stream_cdf(
            lambda x: x @ weight,
            out_shape=(128,),
            sink_uri="/path/to/silver_scores",
            out_col="scores",
            sink_mode="merge",
            commit_every_rows=65_536,
            checkpoint_path="checkpoints/silver_cdf.json",
        )
        tracker.set_stats(stats)
```

---

## Ecosystem (`deltavram-org`)

| Repository | Role |
|---|---|
| [`deltavram`](https://github.com/deltavram-org/deltavram) | Zero-JVM Delta Lake -> VRAM streaming engine, CDF streamer, and DLPack DataLoader |
| [`subbit-runtime`](https://github.com/deltavram-org/subbit-runtime) | Sub-1-bit LLM compression and fused OpenAI Triton GPU inference kernels |
| [`subbit-databricks`](https://github.com/deltavram-org/subbit-databricks) | Azure Databricks Auto Loader Medallion ETL, DAB deployment, and PySpark baseline |

---

## Running Tests & Benchmarks

```bash
# Run full hardware-verified test suite
pytest -v -s

# Run 3-way viability benchmark (Naive deltalake vs. deltavram vs. PySpark)
python benchmarks/bench_viability.py
```
