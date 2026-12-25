"""deltavram: Zero-JVM Direct Delta-to-VRAM streaming engine."""

from .checkpoint import CheckpointStore, StreamCheckpoint
from .delta_stream import DeltaVRAMStream, StreamRunStats, arrow_vector_column_to_numpy
from .hardware import HardwareProfile, probe_hardware
from .loader import DeltaVRAMLoader, OOMGuardStats, VRAMBatch
from .ring_buffer import PinnedVRAMRingBuffer, PipelineStats
from .telemetry import (
    GPUPowerSampler,
    StreamTelemetryRecord,
    TelemetryTracker,
    append_telemetry_jsonl,
)

__all__ = [
    "CheckpointStore",
    "DeltaVRAMLoader",
    "DeltaVRAMStream",
    "GPUPowerSampler",
    "HardwareProfile",
    "OOMGuardStats",
    "PinnedVRAMRingBuffer",
    "PipelineStats",
    "StreamCheckpoint",
    "StreamRunStats",
    "StreamTelemetryRecord",
    "TelemetryTracker",
    "VRAMBatch",
    "append_telemetry_jsonl",
    "arrow_vector_column_to_numpy",
    "probe_hardware",
]
__version__ = "0.2.1"
