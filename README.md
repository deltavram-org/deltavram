# deltavram

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deltavram-org/deltavram/blob/main/notebooks/deltavram_subbit_colab_t4.ipynb)

[![CI](https://github.com/deltavram-org/deltavram/actions/workflows/ci.yml/badge.svg)](https://github.com/deltavram-org/deltavram/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-Zero--JVM-00ADD8.svg)](https://delta-io.github.io/delta-rs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/deltavram-org/deltavram/blob/main/LICENSE)

**Zero-JVM direct Delta Lake to GPU VRAM streaming engine, PyTorch/DLPack DataLoader, and hardened incremental ML pipeline CLI.**

`deltavram` streams Parquet/Delta Lake feature tables straight into GPU VRAM using Rust `deltalake`, Apache Arrow background prefetching, pre-allocated page-locked (pinned) host + VRAM ring buffers, and dual CUDA streams (`copy_stream` + `compute_stream`) synchronized with per-slot `torch.cuda.Event` barriers.

---

## Key Capabilities

- **Unified Pipeline CLI (`deltavram`):** Config-driven `init-config`, `train`, `score`, and `status [--json]` workflow driven by a single `pipeline.yaml` contract (local paths, `abfss://`, `s3://`, `gs://`, and `storage_options` passthrough).
- **Cryptographic Model Integrity:** `deltavram train` writes atomic `.safetensors` weights plus a SHA-256 `manifest.json` pinned to `source_delta_version`, optional `subbit-runtime` SVD compression metadata, and a hard `max_drift_tol` promotion gate. `deltavram score` verifies SHA-256 integrity before allocating GPU VRAM.
- **Zero-JVM Streaming & Hardened Incremental Scoring (`DeltaVRAMStream`):** Auto-bootstraps from snapshot v0 into incremental Change Data Feed (`load_cdf`), normalizes Arrow `string_view` / `arro3` streams, quarantines NaN/Inf/malformed rows into a lineage-stamped Dead-Letter Queue (`dlq_table`) or fails fast when `quarantine_non_finite: false`, commits predictions via atomic `DeltaTable.merge()` with `_deltavram_run_id` / `_source_delta_version` / `_model_sha256` lineage columns, and recovers cleanly via atomic `CheckpointStore` watermarks.
- **PyTorch & DLPack DataLoader (`DeltaVRAMLoader`):** Yields GPU-resident `VRAMBatch` objects implementing `__dlpack__` / `__dlpack_device__` for zero-copy handoff (`torch.from_dlpack(batch)`), deterministic DDP sharding (`rank`, `world_size`, `drop_last`, `set_epoch`), and proactive + reactive CUDA OOM batch-halving (`step_with_oom_guard`).
- **Constant VRAM Footprint:** Streams arbitrary-length tables in `O(num_slots)` GPU memory rather than materializing full Arrow tables in RAM/VRAM.
- **Enterprise Delta Protocol Support:** Uses zero-copy `pyarrow_dataset` by default and automatically falls back to `datafusion` when reading tables with **Deletion Vectors** or **Column Mapping** (`engine="auto"`), with full CPU/DataFusion fallback when CUDA is unavailable.
- **Energy & Throughput Telemetry (`TelemetryTracker`):** Samples live GPU wattage via `pynvml` (with `nvidia-smi` fallback) and appends `deltavram_stream_run` JSONL records ready for `subbit-databricks` Bronze -> Silver -> Gold ingestion.

---

## Verified RTX 3050 Benchmarks

Measured locally on an **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB VRAM, CC 8.6, 16 SMs), Windows 11 / WSL2 Ubuntu 24.04, Python 3.12.3, PyTorch (CUDA), `deltalake`, `pyarrow`, `subbit-runtime`, and `pyspark` + `delta-spark`.

### 1. End-to-End Closed-Loop Scale Benchmark (FP16 vs. `subbit-runtime`)
*Dataset: 200,000 rows x 512-d FP32 (`v0`), `hidden_dim=2048`, `batch_size=2048`, `rank=64`, `epochs=1`; followed by `v1` append (20,000 valid + 50 NaN/Inf poison rows) and `v2` `MERGE` update (5,000 rows) via `python benchmarks/bench_pipeline_e2e.py`.*

| Variant | Stage | Rows | DLQ | Wall Time | Throughput | Peak VRAM | Avg Power | Energy | Efficiency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | `train` (`v0`) | 199,795 | 0 | 2,961.1 ms | 67,474.2 rows/s | 88.75 MB | 16.0 W | 47.32 J | 4,221.9 rows/J |
| `fp16` | `score_snapshot` (`v0`) | 200,000 | 0 | 10,004.5 ms | 19,991.0 rows/s | **33.70 MB** | 11.6 W | 115.94 J | 1,725.0 rows/J |
| `fp16` | `score_cdf` (`v1..v2`) | 25,000 | 50 | 1,909.9 ms | 13,090.0 rows/s | **33.70 MB** | 4.5 W | 8.62 J | 2,898.6 rows/J |
| `subbit` | `train` (`v0`) | 199,795 | 0 | 2,317.3 ms | 86,218.7 rows/s | 237.12 MB | 15.1 W | 35.08 J | 5,695.9 rows/J |
| `subbit` | `score_snapshot` (`v0`) | 200,000 | 0 | 10,156.0 ms | 19,692.8 rows/s | **49.59 MB** | 11.3 W | 114.27 J | 1,750.3 rows/J |
| `subbit` | `score_cdf` (`v1..v2`) | 25,000 | 50 | **1,714.2 ms** | **14,583.8 rows/s** | **49.59 MB** | 5.0 W | **8.50 J** | **2,940.3 rows/J** |

- **Constant VRAM:** Peak scoring VRAM stayed identical between 200,000-row snapshots and 25,000-row CDF runs (`33.70 MB` FP16, `49.59 MB` `subbit`).
- **Incremental CDF Gains:** Scoring `v1..v2` completed **~5.8x faster** (`1.71 s` vs. `10.16 s`) using **~13.4x less energy** (`8.50 J` vs. `114.27 J`) while quarantining 100% of injected NaN/Inf rows (`0.1996%` quarantine rate).
- **Artifact Size & Drift Guard:** `subbit` (`rank=64`) compressed `model.safetensors` **61.38x** (`2,056.30 KB` -> `33.50 KB`); on this 1-epoch synthetic regression MLP, `mean_abs_drift` measured `0.70128`, demonstrating why `train.max_drift_tol` is enforced before promoting aggressively compressed weights.

### 2. Microbenchmark: Full-Table Delta -> GPU FP16 MLP (`512 -> 1024 -> 128`) + D2H
*Dataset: 50,000 rows x 512-d FP32 (`102.4 MB`), `batch_size=2048` via `python benchmarks/bench_viability.py`.*

| Engine | Wall Time | Throughput | Peak VRAM | vs. Naive |
|---|---:|---:|---:|---:|
| Naive `deltalake` + PyTorch sync | 278.75 ms | 179,372 rows/s | 17.17 MB | 1.00x |
| `deltavram` (Cold Ring Alloc) | 335.92 ms | 148,844 rows/s | 29.75 MB | 0.83x |
| **`deltavram` (Warm Reusable Ring)** | **170.43 ms** | **293,377 rows/s** | **29.75 MB** | **1.64x** |
| PySpark `mapInArrow` (Warm) | 1,120.31 ms | 44,630 rows/s | — | 6.57x slower than `deltavram` |
| PySpark `mapInArrow` (Cold + JVM) | 27,348.97 ms | 1,828 rows/s | — | 160.47x slower than `deltavram` |

> **Honest note on cold-start:** One-time `cudaHostAlloc` page-locking + stream creation adds ~165 ms on WSL2 (`335.92 ms` cold vs. `170.43 ms` warm). Reuse `with DeltaVRAMStream(...) as stream:` or `DeltaVRAMLoader` across epochs, polls, or multi-GB tables to amortize this to zero.

### 3. Constant-VRAM Streaming Verification
- `DeltaVRAMLoader` over 10,000 rows (`10.2 MB`): **`1.05 MB`** peak VRAM allocated.
- `PinnedVRAMRingBuffer.stream_to_host()` over 50 batches (`52.4 MB` H2D): **`11.86 MB`** peak VRAM allocated.

---

### 4. Out-of-Core Scale, `s3://` Prefetching, & Numerical Parity (RTX 3050 4 GB)

* **Out-of-Core Flat VRAM (`12.29 GB` on 4 GB GPU):** Streamed 12.29 GB of Delta Lake vectors through `DeltaVRAMStream` at a flat **73.8 MB** allocated VRAM (zero OOMs, zero memory creep).
* **Cloud Object-Store Overlap (`s3://`):** Background-threaded HTTP 206 Parquet range prefetching (`prefetch_batches=3`) delivered **1.78× higher throughput** and **3.87× lower time-to-first-batch** vs. naive full-table S3 loads.
* **Exact Numerical & ID Parity (20,000 rows, multi-partition Delta sink):**
  * **FP16:** `max_abs_err = 0.00e+00`, `cosine_sim = 1.00000000`, exact row-ID preservation.
  * **FP32:** `max_abs_err = 1.55e-06`, `mean_abs_err = 1.65e-07`, `cosine_sim = 1.00000000`, exact row-ID preservation.

![Out-of-Core Flat VRAM](assets/out_of_core_flat_vram.png)
![S3 Streaming Benchmark](assets/s3_streaming_benchmark.png)

## Installation

Requires Linux (or WSL2 Ubuntu) with Python 3.10+ and PyTorch 2.2+ (CUDA GPU optional; CPU/DataFusion fallback supported).

```bash
# Install directly from GitHub
pip install "git+[https://github.com/deltavram-org/deltavram.git](https://github.com/deltavram-org/deltavram.git)"

# Or clone for local development
git clone [https://github.com/deltavram-org/deltavram.git](https://github.com/deltavram-org/deltavram.git)
cd deltavram
pip install -e ".[dev,telemetry]"
```

---

## Quickstart

### 1. Unified Pipeline CLI (`init-config` -> `train` -> `score` -> `status`)

```bash
# Generate a starter pipeline.yaml
deltavram init-config pipeline.yaml

# Train from Delta source, optionally compress via subbit-runtime, emit SHA-256 manifest.json
deltavram train pipeline.yaml

# Run verified snapshot bootstrap (first run) or incremental CDF scoring + DLQ quarantine + atomic MERGE
deltavram score pipeline.yaml

# Inspect Delta versions, checkpoint watermarks, manifest integrity, and telemetry count
deltavram status pipeline.yaml --json
```

See [`examples/pipeline.yaml`](examples/pipeline.yaml) for the complete schema covering `data.storage_options`, `model.compression` (`fp16` or `subbit`), `train.max_drift_tol`, `score.quarantine_non_finite`, and `telemetry.jsonl_path`.

### 2. Direct PyTorch / DLPack Training & Calibration (`DeltaVRAMLoader`)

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

### 3. Incremental Delta CDF Streaming + Atomic `MERGE` (`DeltaVRAMStream`)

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
        jsonl_path="telemetry/deltavram_stream_runs/runs.jsonl",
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
| [`deltavram`](https://github.com/deltavram-org/deltavram) | Zero-JVM Delta Lake -> VRAM streaming engine, DLPack DataLoader, and unified `train`/`score` CLI |
| [`subbit-runtime`](https://github.com/deltavram-org/subbit-runtime) | Sub-1-bit model compression (`FactorizedBinaryLinear`) and fused OpenAI Triton GPU inference kernels |
| [`subbit-databricks`](https://github.com/deltavram-org/subbit-databricks) | Azure Databricks Auto Loader Medallion ETL (`gold_deltavram_run_summary`), DAB deployment, and PySpark `mapInArrow` conduit |

---

## Running Tests & Benchmarks

```bash
# Run full hardware-verified test suite (GPU + CPU fallback + protocol + E2E)
pytest -v

# Simulate CPU-only CI suite
CUDA_VISIBLE_DEVICES="" pytest -v

# Run 200k-row closed-loop FP16 vs. subbit scale benchmark + Medallion ETL
python benchmarks/bench_pipeline_e2e.py

# Run 3-way engine viability microbenchmark (Naive deltalake vs. deltavram vs. PySpark)
python benchmarks/bench_viability.py
```
