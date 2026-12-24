from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigValidationError(ValueError):
    """Raised when a pipeline.yaml configuration fails schema or bounds validation."""


def _is_remote_uri(value: str) -> bool:
    return "://" in value or value.startswith("dbfs:/")


def _resolve_uri_or_path(raw: str, base_dir: Path) -> str:
    if _is_remote_uri(raw):
        return raw
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


@dataclass(slots=True)
class DataConfig:
    source_table: str
    target_table: str
    dlq_table: str
    id_col: str = "id"
    feature_col: str = "features"
    label_col: str | None = "label"
    feature_dim: int = 512
    storage_options: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ModelConfig:
    architecture: str = "mlp"
    hidden_dim: int = 1024
    output_dim: int = 1
    compression: str = "fp16"  # "fp16" | "subbit"
    rank: int = 16


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-3
    loss: str = "mse"  # "mse" | "bce"
    val_fraction: float = 0.1
    max_drift_tol: float = 0.05
    seed: int = 42
    device: str = "auto"  # "auto" | "cuda" | "cpu"


@dataclass(slots=True)
class ScoreConfig:
    mode: str = "cdf"  # "snapshot" | "cdf"
    batch_size: int = 1024
    ring_slots: int = 3
    commit_every_rows: int = 10_000
    checkpoint_path: str = ""
    quarantine_non_finite: bool = True
    score_col: str = "prediction"
    device: str = "auto"


@dataclass(slots=True)
class TelemetryConfig:
    jsonl_path: str = ""
    sample_interval_ms: int = 100
    enabled: bool = True


@dataclass(slots=True)
class PipelineConfig:
    pipeline_name: str
    artifact_dir: Path
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    @property
    def manifest_path(self) -> Path:
        return self.artifact_dir / "manifest.json"

    @property
    def model_path(self) -> Path:
        return self.artifact_dir / "model.safetensors"

    def validate(self) -> None:
        errors: list[str] = []

        if not self.pipeline_name or not self.pipeline_name.strip():
            errors.append("pipeline_name must be a non-empty string.")

        if not self.data.source_table:
            errors.append("data.source_table is required.")
        if not self.data.target_table:
            errors.append("data.target_table is required.")
        if not self.data.dlq_table:
            errors.append("data.dlq_table is required.")
        if not self.data.id_col or not self.data.feature_col:
            errors.append("data.id_col and data.feature_col must be non-empty.")
        if self.data.feature_dim <= 0:
            errors.append(f"data.feature_dim must be > 0 (got {self.data.feature_dim}).")

        if self.model.hidden_dim <= 0:
            errors.append(f"model.hidden_dim must be > 0 (got {self.model.hidden_dim}).")
        if self.model.output_dim <= 0:
            errors.append(f"model.output_dim must be > 0 (got {self.model.output_dim}).")
        if self.model.compression not in {"fp16", "subbit"}:
            errors.append(
                f"model.compression must be 'fp16' or 'subbit' (got {self.model.compression!r})."
            )
        if self.model.rank <= 0:
            errors.append(f"model.rank must be > 0 (got {self.model.rank}).")

        if self.train.epochs <= 0:
            errors.append(f"train.epochs must be > 0 (got {self.train.epochs}).")
        if self.train.batch_size <= 0:
            errors.append(f"train.batch_size must be > 0 (got {self.train.batch_size}).")
        if self.train.lr <= 0:
            errors.append(f"train.lr must be > 0 (got {self.train.lr}).")
        if self.train.loss not in {"mse", "bce"}:
            errors.append(f"train.loss must be 'mse' or 'bce' (got {self.train.loss!r}).")
        if not (0.0 <= self.train.val_fraction < 1.0):
            errors.append(f"train.val_fraction must be in [0.0, 1.0) (got {self.train.val_fraction}).")
        if self.train.max_drift_tol < 0:
            errors.append(f"train.max_drift_tol must be >= 0 (got {self.train.max_drift_tol}).")
        if self.train.device not in {"auto", "cuda", "cpu"}:
            errors.append(
                f"train.device must be 'auto', 'cuda', or 'cpu' (got {self.train.device!r})."
            )

        if self.score.mode not in {"snapshot", "cdf"}:
            errors.append(f"score.mode must be 'snapshot' or 'cdf' (got {self.score.mode!r}).")
        if self.score.batch_size <= 0:
            errors.append(f"score.batch_size must be > 0 (got {self.score.batch_size}).")
        if self.score.ring_slots < 2:
            errors.append(f"score.ring_slots must be >= 2 for DMA overlap (got {self.score.ring_slots}).")
        if self.score.commit_every_rows <= 0:
            errors.append(f"score.commit_every_rows must be > 0 (got {self.score.commit_every_rows}).")
        if self.score.device not in {"auto", "cuda", "cpu"}:
            errors.append(
                f"score.device must be 'auto', 'cuda', or 'cpu' (got {self.score.device!r})."
            )

        if self.telemetry.sample_interval_ms <= 0:
            errors.append(
                f"telemetry.sample_interval_ms must be > 0 (got {self.telemetry.sample_interval_ms})."
            )

        if errors:
            raise ConfigValidationError("Invalid pipeline configuration:\n  - " + "\n  - ".join(errors))


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key, {})
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ConfigValidationError(f"Section {key!r} must be a YAML mapping.")
    return val


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Pipeline config must be a YAML mapping: {config_path}")

    base_dir = config_path.parent
    pipeline_name = str(raw.get("pipeline_name", "")).strip()
    artifact_raw = str(raw.get("artifact_dir", f"./artifacts/{pipeline_name or 'default'}"))
    artifact_dir = Path(_resolve_uri_or_path(artifact_raw, base_dir))

    data_raw = _section(raw, "data")
    if not data_raw:
        raise ConfigValidationError("Missing required 'data' section in pipeline config.")

    source_raw = str(data_raw.get("source_table", ""))
    target_raw = str(data_raw.get("target_table", ""))
    dlq_raw = str(data_raw.get("dlq_table", str(artifact_dir / "dlq_delta")))

    data_cfg = DataConfig(
        source_table=_resolve_uri_or_path(source_raw, base_dir) if source_raw else "",
        target_table=_resolve_uri_or_path(target_raw, base_dir) if target_raw else "",
        dlq_table=_resolve_uri_or_path(dlq_raw, base_dir) if dlq_raw else "",
        id_col=str(data_raw.get("id_col", "id")),
        feature_col=str(data_raw.get("feature_col", "features")),
                label_col=(
            "label"
            if "label_col" not in data_raw
            else (None if data_raw["label_col"] is None else str(data_raw["label_col"]))
        ),
        feature_dim=int(data_raw.get("feature_dim", 512)),
        storage_options={str(k): str(v) for k, v in dict(data_raw.get("storage_options", {})).items()},
    )

    model_raw = _section(raw, "model")
    model_cfg = ModelConfig(
        architecture=str(model_raw.get("architecture", "mlp")),
        hidden_dim=int(model_raw.get("hidden_dim", 1024)),
        output_dim=int(model_raw.get("output_dim", 1)),
        compression=str(model_raw.get("compression", "fp16")).lower(),
        rank=int(model_raw.get("rank", 16)),
    )

    train_raw = _section(raw, "train")
    train_cfg = TrainConfig(
        epochs=int(train_raw.get("epochs", 3)),
        batch_size=int(train_raw.get("batch_size", 256)),
        lr=float(train_raw.get("lr", 1e-3)),
        loss=str(train_raw.get("loss", "mse")).lower(),
        val_fraction=float(train_raw.get("val_fraction", 0.1)),
        max_drift_tol=float(train_raw.get("max_drift_tol", 0.05)),
        seed=int(train_raw.get("seed", 42)),
        device=str(train_raw.get("device", "auto")).lower(),
    )

    score_raw = _section(raw, "score")
    ckpt_raw = score_raw.get("checkpoint_path")
    ckpt_resolved = (
        _resolve_uri_or_path(str(ckpt_raw), base_dir)
        if ckpt_raw
        else str(artifact_dir / "checkpoint.json")
    )
    score_cfg = ScoreConfig(
        mode=str(score_raw.get("mode", "cdf")).lower(),
        batch_size=int(score_raw.get("batch_size", 1024)),
        ring_slots=int(score_raw.get("ring_slots", 3)),
        commit_every_rows=int(score_raw.get("commit_every_rows", 10_000)),
        checkpoint_path=ckpt_resolved,
        quarantine_non_finite=bool(score_raw.get("quarantine_non_finite", True)),
        score_col=str(score_raw.get("score_col", "prediction")),
        device=str(score_raw.get("device", "auto")).lower(),
    )

    tel_raw = _section(raw, "telemetry")
    jsonl_raw = tel_raw.get("jsonl_path")
    jsonl_resolved = (
        _resolve_uri_or_path(str(jsonl_raw), base_dir)
        if jsonl_raw
        else str(artifact_dir / "telemetry.jsonl")
    )
    telemetry_cfg = TelemetryConfig(
        jsonl_path=jsonl_resolved,
        sample_interval_ms=int(tel_raw.get("sample_interval_ms", 100)),
        enabled=bool(tel_raw.get("enabled", True)),
    )

    cfg = PipelineConfig(
        pipeline_name=pipeline_name,
        artifact_dir=artifact_dir,
        data=data_cfg,
        model=model_cfg,
        train=train_cfg,
        score=score_cfg,
        telemetry=telemetry_cfg,
    )
    cfg.validate()
    return cfg
