"""Hardware-verified tests for Vertical Slice 4C (NVML/nvidia-smi JSONL telemetry)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import write_deltalake

from deltavram import DeltaVRAMStream, TelemetryTracker

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _write_table(uri: Path, n_rows: int = 1024, dim: int = 128) -> None:
    rng = np.random.default_rng(5)
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, dim)).astype(np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(feats.reshape(-1)), list_size=dim)
    write_deltalake(
        str(uri),
        pa.table({"id": pa.array(ids, type=pa.int64()), "features": fsl}),
        mode="error",
    )


@CUDA_REQUIRED
def test_telemetry_tracker_records_stream_run_to_jsonl(tmp_path: Path) -> None:
    src_uri = tmp_path / "tel_src"
    jsonl_path = tmp_path / "telemetry" / "bronze" / "deltavram_runs.jsonl"
    _write_table(src_uri, n_rows=1024, dim=128)

    weight = torch.randn(128, 32, device="cuda:0", dtype=torch.float16)
    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=128,
        batch_size=256,
    )

    with TelemetryTracker(
        mode="snapshot",
        table_uri=src_uri,
        jsonl_path=jsonl_path,
        extra={"workload": "unit_test"},
    ) as tracker:
        stats = stream.stream_snapshot(lambda x: x @ weight, out_shape=(32,))
        tracker.set_stats(stats)

    assert tracker.record is not None
    rec = tracker.record
    print(
        f"\n[TELEMETRY] gpu={rec.gpu_name} | {rec.rows_per_sec:,.0f} rows/s | "
        f"peak_vram={rec.peak_vram_mb:.2f} MB | power={rec.avg_power_watts} W "
        f"({rec.power_source}) | rows/J={rec.rows_per_joule}"
    )

    assert rec.record_type == "deltavram_stream_run"
    assert rec.rows == 1024
    assert rec.wall_ms > 0.0
    assert rec.rows_per_sec > 0.0
    assert rec.peak_vram_mb > 0.0
    assert rec.extra == {"workload": "unit_test"}

    if rec.avg_power_watts is not None:
        assert rec.avg_power_watts > 0.0
        assert rec.energy_joules is not None and rec.energy_joules > 0.0
        assert rec.rows_per_joule is not None and rec.rows_per_joule > 0.0

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["run_id"] == rec.run_id
    assert parsed["rows"] == 1024
    assert parsed["read_engine"] == "pyarrow_dataset"


@CUDA_REQUIRED
def test_telemetry_tracker_appends_multiple_runs_and_skips_on_error(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "runs.jsonl"

    # Run 1 succeeds
    with TelemetryTracker(mode="loader", table_uri="/tmp/t1", jsonl_path=jsonl_path, sample_power=False) as t1:
        t1.set_counts(rows=500, batches=2, read_engine="pyarrow_dataset")

    # Run 2 raises -> must NOT append a partial record
    with pytest.raises(RuntimeError, match="boom"):
        with TelemetryTracker(mode="loader", table_uri="/tmp/t2", jsonl_path=jsonl_path, sample_power=False):
            raise RuntimeError("boom")

    # Run 3 succeeds -> total lines must be 2
    with TelemetryTracker(mode="loader", table_uri="/tmp/t3", jsonl_path=jsonl_path, sample_power=False) as t3:
        t3.set_counts(rows=800, batches=4, read_engine="datafusion")

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["rows"] == 500
    assert json.loads(lines[1])["rows"] == 800
    assert json.loads(lines[1])["read_engine"] == "datafusion"
