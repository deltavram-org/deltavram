"""Crash-safe atomic checkpoint store for Delta snapshot and CDF GPU streams."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class StreamCheckpoint:
    mode: Literal["snapshot", "cdf"]
    table_uri: str
    delta_version: int
    rows_committed: int
    cdf_next_version: int | None
    updated_at_utc: str


class CheckpointStore:
    """Persists stream watermarks atomically (write temp -> fsync -> os.replace)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> StreamCheckpoint | None:
        if not self.path.exists():
            return None
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return StreamCheckpoint(
            mode=raw["mode"],
            table_uri=str(raw["table_uri"]),
            delta_version=int(raw["delta_version"]),
            rows_committed=int(raw["rows_committed"]),
            cdf_next_version=(
                None if raw.get("cdf_next_version") is None else int(raw["cdf_next_version"])
            ),
            updated_at_utc=str(raw["updated_at_utc"]),
        )

    def save(
        self,
        *,
        mode: Literal["snapshot", "cdf"],
        table_uri: str,
        delta_version: int,
        rows_committed: int,
        cdf_next_version: int | None = None,
    ) -> StreamCheckpoint:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ckpt = StreamCheckpoint(
            mode=mode,
            table_uri=str(table_uri),
            delta_version=int(delta_version),
            rows_committed=int(rows_committed),
            cdf_next_version=None if cdf_next_version is None else int(cdf_next_version),
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        payload = json.dumps(asdict(ckpt), indent=2)
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.path)
        return ckpt

    def reset(self) -> None:
        if self.path.exists():
            self.path.unlink()
