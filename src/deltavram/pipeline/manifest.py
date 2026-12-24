from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from deltalake import DeltaTable
from deltalake.exceptions import TableNotFoundError


class ManifestVerificationError(RuntimeError):
    """Raised when a model artifact is missing or fails SHA-256 integrity verification."""


def compute_file_sha256(path: str | Path, chunk_bytes: int = 1024 * 1024) -> str:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def get_delta_table_version(
    table_uri: str,
    storage_options: dict[str, str] | None = None,
) -> int | None:
    try:
        dt = DeltaTable(table_uri, storage_options=storage_options or None)
        return int(dt.version())
    except (TableNotFoundError, FileNotFoundError):
        return None


@dataclass(slots=True)
class ModelManifest:
    pipeline_name: str
    run_id: str
    source_table: str
    source_delta_version: int
    model_file: str
    model_sha256: str
    architecture: str
    feature_dim: int
    hidden_dim: int
    output_dim: int
    compression: str
    rank: int
    train_loss: float
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    fp16_vs_packed_max_abs_diff: float | None = None
    fp16_vs_packed_mean_abs_diff: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelManifest:
        return cls(
            pipeline_name=str(payload["pipeline_name"]),
            run_id=str(payload["run_id"]),
            source_table=str(payload["source_table"]),
            source_delta_version=int(payload["source_delta_version"]),
            model_file=str(payload["model_file"]),
            model_sha256=str(payload["model_sha256"]),
            architecture=str(payload["architecture"]),
            feature_dim=int(payload["feature_dim"]),
            hidden_dim=int(payload["hidden_dim"]),
            output_dim=int(payload["output_dim"]),
            compression=str(payload["compression"]),
            rank=int(payload["rank"]),
            train_loss=float(payload["train_loss"]),
            created_at_utc=str(payload.get("created_at_utc", "")),
            fp16_vs_packed_max_abs_diff=(
                None
                if payload.get("fp16_vs_packed_max_abs_diff") is None
                else float(payload["fp16_vs_packed_max_abs_diff"])
            ),
            fp16_vs_packed_mean_abs_diff=(
                None
                if payload.get("fp16_vs_packed_mean_abs_diff") is None
                else float(payload["fp16_vs_packed_mean_abs_diff"])
            ),
            extra=dict(payload.get("extra", {})),
        )


def save_manifest(manifest: ModelManifest, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, dest)
    return dest


def load_manifest(path: str | Path) -> ModelManifest:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return ModelManifest.from_dict(payload)


def verify_manifest(manifest_path: str | Path) -> tuple[ModelManifest, Path]:
    m_path = Path(manifest_path).resolve()
    try:
        manifest = load_manifest(m_path)
    except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise ManifestVerificationError(f"Failed to read manifest at {m_path}: {exc}") from exc

    model_path = Path(manifest.model_file)
    if not model_path.is_absolute():
        model_path = (m_path.parent / model_path).resolve()

    if not model_path.is_file():
        raise ManifestVerificationError(f"Model artifact listed in manifest is missing: {model_path}")

    actual_sha = compute_file_sha256(model_path)
    if actual_sha != manifest.model_sha256:
        raise ManifestVerificationError(
            f"SHA-256 mismatch for {model_path.name}: expected {manifest.model_sha256}, got {actual_sha}"
        )

    return manifest, model_path
