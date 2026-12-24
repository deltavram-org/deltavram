from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from deltavram.telemetry import TelemetryTracker


def test_telemetry_tracker_writes_jsonl_and_skips_on_error_cpu_safe(tmp_path: Path) -> None:
    jsonl = tmp_path / "telemetry.jsonl"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    with TelemetryTracker(
        mode="score_snapshot",
        table_uri="./lake/features",
        jsonl_path=jsonl,
        device=device,
        sample_power=False,
        extra={"pipeline_name": "telemetry_unit"},
    ) as tracker:
        tracker.set_counts(rows=120, batches=3, read_engine="pyarrow_cpu", start_version=1, end_version=2)

    lines = jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["record_type"] == "deltavram_stream_run"
    assert rec["rows"] == 120
    assert rec["batches"] == 3
    assert rec["extra"]["pipeline_name"] == "telemetry_unit"

    # Exception inside context must NOT append partial/corrupted telemetry
    with pytest.raises(RuntimeError, match="boom"):
        with TelemetryTracker(
            mode="score_cdf",
            table_uri="./lake/features",
            jsonl_path=jsonl,
            device=device,
            sample_power=False,
        ) as tracker:
            tracker.set_counts(rows=50, batches=1)
            raise RuntimeError("boom")

    assert len(jsonl.read_text(encoding="utf-8").strip().splitlines()) == 1
