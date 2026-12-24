"""GPU power (NVML / nvidia-smi), VRAM, and throughput JSONL telemetry for deltavram."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .delta_stream import StreamRunStats


def _package_version() -> str:
    try:
        return importlib.metadata.version("deltavram")
    except importlib.metadata.PackageNotFoundError:
        return "0.2.0"


class GPUPowerSampler:
    """
    Lightweight background GPU wattage sampler.

    Prefers `pynvml` (sub-millisecond C call), falls back to `nvidia-smi` on WSL2/Linux,
    and degrades cleanly to `power_source="unavailable"` if power sensors are inaccessible.
    """

    def __init__(self, device_index: int = 0, interval_sec: float = 0.05) -> None:
        self.device_index = int(device_index)
        self.interval_sec = max(0.01, float(interval_sec))
        self.samples_watts: list[float] = []
        self.power_source: str = "unavailable"

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._nvml_handle = None
        self._nvidia_smi_bin = shutil.which("nvidia-smi")

    def _init_backend(self) -> None:
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self.power_source = "pynvml"
            return
        except Exception:
            self._nvml = None
            self._nvml_handle = None

        if self._nvidia_smi_bin:
            self.power_source = "nvidia-smi"
        else:
            self.power_source = "unavailable"

    def _read_once(self) -> float | None:
        if self._nvml is not None and self._nvml_handle is not None:
            try:
                mw = self._nvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                return float(mw) / 1000.0
            except Exception:
                return None

        if self._nvidia_smi_bin:
            try:
                res = subprocess.run(
                    [
                        self._nvidia_smi_bin,
                        f"--id={self.device_index}",
                        "--query-gpu=power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.0,
                    check=False,
                )
                raw = res.stdout.strip().splitlines()[0].strip() if res.stdout.strip() else ""
                if raw and raw.upper() not in {"[N/A]", "N/A", "[NOT SUPPORTED]"}:
                    return float(raw)
            except Exception:
                return None
        return None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            val = self._read_once()
            if val is not None and val > 0.0:
                self.samples_watts.append(val)

    def start(self) -> GPUPowerSampler:
        self._init_backend()
        # Capture one immediate reading so short (<50 ms) runs still record wattage
        first = self._read_once()
        if first is not None and first > 0.0:
            self.samples_watts.append(first)
        if self.power_source != "unavailable":
            self._thread = threading.Thread(
                target=self._loop, name="deltavram-power-sampler", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._nvml_handle = None

    @property
    def avg_watts(self) -> float | None:
        if not self.samples_watts:
            return None
        return round(sum(self.samples_watts) / len(self.samples_watts), 3)

    @property
    def max_watts(self) -> float | None:
        if not self.samples_watts:
            return None
        return round(max(self.samples_watts), 3)

    def __enter__(self) -> GPUPowerSampler:
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


@dataclass(frozen=True)
class StreamTelemetryRecord:
    record_type: str
    run_id: str
    timestamp_utc: str
    deltavram_version: str
    python_version: str
    torch_version: str
    cuda_version: str
    host_os: str
    gpu_name: str
    gpu_sm_count: int
    gpu_vram_gb: float
    mode: str
    read_engine: str
    table_uri: str
    start_version: int
    end_version: int
    batches: int
    rows: int
    skipped_rows: int
    wall_ms: float
    rows_per_sec: float
    peak_vram_mb: float
    avg_power_watts: float | None
    max_power_watts: float | None
    energy_joules: float | None
    rows_per_joule: float | None
    power_source: str
    extra: dict[str, Any] = field(default_factory=dict)


def append_telemetry_jsonl(path: str | Path, record: StreamTelemetryRecord) -> Path:
    """Append a single telemetry record as a JSONL line (compatible with Auto Loader)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        fh.flush()
    return target


class TelemetryTracker:
    """
    Context manager that measures GPU peak VRAM, wall latency, throughput, and NVML wattage
    for any `DeltaVRAMStream` or `DeltaVRAMLoader` run, optionally appending Bronze JSONL.
    """

    def __init__(
        self,
        *,
        mode: str,
        table_uri: str | Path,
        jsonl_path: str | Path | None = None,
        device: str | torch.device = "cuda:0",
        sample_power: bool = True,
        power_interval_sec: float = 0.05,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.mode = str(mode)
        self.table_uri = str(table_uri)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.device = torch.device(device)
        self.sample_power = bool(sample_power)
        self.power_interval_sec = float(power_interval_sec)
        self.extra = dict(extra) if extra else {}

        self.read_engine = "unknown"
        self.start_version = -1
        self.end_version = -1
        self.batches = 0
        self.rows = 0
        self.skipped_rows = 0
        self.record: StreamTelemetryRecord | None = None

        self._t0 = 0.0
        self._sampler: GPUPowerSampler | None = None

    def set_stats(self, stats: StreamRunStats) -> None:
        """Populate row/batch/version metadata directly from a `StreamRunStats` object."""
        self.mode = stats.mode
        self.read_engine = stats.read_engine
        self.start_version = stats.start_version
        self.end_version = stats.end_version
        self.batches = stats.batches_committed
        self.rows = stats.rows_committed
        self.skipped_rows = stats.skipped_rows

    def set_counts(
        self,
        *,
        rows: int,
        batches: int,
        read_engine: str = "pyarrow_dataset",
        start_version: int = 0,
        end_version: int = 0,
        skipped_rows: int = 0,
    ) -> None:
        """Populate run metadata manually (e.g., after iterating `DeltaVRAMLoader`)."""
        self.rows = int(rows)
        self.batches = int(batches)
        self.read_engine = str(read_engine)
        self.start_version = int(start_version)
        self.end_version = int(end_version)
        self.skipped_rows = int(skipped_rows)

    def __enter__(self) -> TelemetryTracker:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            if self.sample_power:
                idx = self.device.index if self.device.index is not None else 0
                self._sampler = GPUPowerSampler(
                    device_index=idx,
                    interval_sec=self.power_interval_sec,
                ).start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._sampler is not None:
            self._sampler.stop()

        # Never emit partial or corrupted telemetry when a run raises an exception
        if exc_type is not None:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            props = torch.cuda.get_device_properties(self.device)
            gpu_name = props.name
            gpu_sm_count = int(props.multi_processor_count)
            gpu_vram_gb = round(props.total_memory / 1e9, 3)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(self.device) / 1e6, 3)
        else:
            gpu_name = "cpu"
            gpu_sm_count = 0
            gpu_vram_gb = 0.0
            peak_vram_mb = 0.0

        wall_sec = max(1e-9, time.perf_counter() - self._t0)
        wall_ms = round(wall_sec * 1e3, 3)
        rows_per_sec = round(self.rows / wall_sec, 2)

        avg_w = self._sampler.avg_watts if self._sampler is not None else None
        max_w = self._sampler.max_watts if self._sampler is not None else None
        power_src = self._sampler.power_source if self._sampler is not None else "disabled"

        if avg_w is not None and avg_w > 0.0:
            energy_j = round(avg_w * wall_sec, 4)
            rows_per_j = round(self.rows / (avg_w * wall_sec), 2) if self.rows > 0 else 0.0
        else:
            energy_j = None
            rows_per_j = None

        self.record = StreamTelemetryRecord(
            record_type="deltavram_stream_run",
            run_id=uuid.uuid4().hex[:12],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            deltavram_version=_package_version(),
            python_version=platform.python_version(),
            torch_version=str(torch.__version__),
            cuda_version=str(torch.version.cuda),
            host_os=platform.platform(),
            gpu_name=gpu_name,
            gpu_sm_count=gpu_sm_count,
            gpu_vram_gb=gpu_vram_gb,
            mode=self.mode,
            read_engine=self.read_engine,
            table_uri=self.table_uri,
            start_version=self.start_version,
            end_version=self.end_version,
            batches=self.batches,
            rows=self.rows,
            skipped_rows=self.skipped_rows,
            wall_ms=wall_ms,
            rows_per_sec=rows_per_sec,
            peak_vram_mb=peak_vram_mb,
            avg_power_watts=avg_w,
            max_power_watts=max_w,
            energy_joules=energy_j,
            rows_per_joule=rows_per_j,
            power_source=power_src,
            extra=self.extra,
        )

        if self.jsonl_path is not None:
            append_telemetry_jsonl(self.jsonl_path, self.record)
