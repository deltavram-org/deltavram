from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from deltavram.pipeline.config import ConfigValidationError, load_pipeline_config
from deltavram.pipeline.manifest import (
    ManifestVerificationError,
    get_delta_table_version,
    verify_manifest,
)

_STARTER_YAML = """pipeline_name: "demo_pipeline"
artifact_dir: "./artifacts/demo_pipeline"

data:
  source_table: "./lake/features_delta"
  target_table: "./lake/predictions_delta"
  dlq_table: "./lake/predictions_dlq_delta"
  id_col: "id"
  feature_col: "features"
  label_col: "label"
  feature_dim: 512

model:
  architecture: "mlp"
  hidden_dim: 1024
  output_dim: 1
  compression: "fp16"       # "fp16" | "subbit"
  rank: 16

train:
  epochs: 3
  batch_size: 256
  lr: 0.001
  loss: "mse"               # "mse" | "bce"
  val_fraction: 0.1
  max_drift_tol: 0.05
  seed: 42
  device: "auto"

score:
  mode: "cdf"               # "snapshot" | "cdf"
  batch_size: 1024
  ring_slots: 3
  commit_every_rows: 10000
  quarantine_non_finite: true
  score_col: "prediction"
  device: "auto"

telemetry:
  sample_interval_ms: 100
  enabled: true
"""


def _collect_status(config_path: str) -> dict[str, Any]:
    cfg = load_pipeline_config(config_path)
    storage_opts = cfg.data.storage_options or None

    source_ver = get_delta_table_version(cfg.data.source_table, storage_opts)
    target_ver = get_delta_table_version(cfg.data.target_table, storage_opts)
    dlq_ver = get_delta_table_version(cfg.data.dlq_table, storage_opts)

    manifest_status = "missing"
    manifest_info: dict[str, Any] | None = None
    if cfg.manifest_path.is_file():
        try:
            manifest, model_path = verify_manifest(cfg.manifest_path)
            manifest_status = "verified"
            manifest_info = {
                "run_id": manifest.run_id,
                "source_delta_version": manifest.source_delta_version,
                "compression": manifest.compression,
                "model_file": str(model_path),
                "model_sha256": manifest.model_sha256,
                "train_loss": manifest.train_loss,
            }
        except ManifestVerificationError as exc:
            manifest_status = f"invalid: {exc}"

    ckpt_path = Path(cfg.score.checkpoint_path)
    checkpoint_data: dict[str, Any] | None = None
    if ckpt_path.is_file():
        try:
            checkpoint_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            checkpoint_data = {"error": "corrupted checkpoint JSON"}

    tel_path = Path(cfg.telemetry.jsonl_path)
    telemetry_records = 0
    if tel_path.is_file():
        telemetry_records = sum(
            1 for line in tel_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )

    return {
        "pipeline_name": cfg.pipeline_name,
        "artifact_dir": str(cfg.artifact_dir),
        "source_table": cfg.data.source_table,
        "source_delta_version": source_ver,
        "target_table": cfg.data.target_table,
        "target_delta_version": target_ver,
        "dlq_table": cfg.data.dlq_table,
        "dlq_delta_version": dlq_ver,
        "manifest_status": manifest_status,
        "manifest": manifest_info,
        "checkpoint_path": str(ckpt_path),
        "checkpoint": checkpoint_data,
        "telemetry_jsonl": str(tel_path),
        "telemetry_records": telemetry_records,
    }


def _cmd_status(args: argparse.Namespace) -> int:
    report = _collect_status(args.config)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Pipeline: {report['pipeline_name']}")
    print(f"  Source table : {report['source_table']} (version={report['source_delta_version']})")
    print(f"  Target table : {report['target_table']} (version={report['target_delta_version']})")
    print(f"  DLQ table    : {report['dlq_table']} (version={report['dlq_delta_version']})")
    print(f"  Manifest     : {report['manifest_status']}")
    if report["manifest"]:
        m = report["manifest"]
        print(
            f"    run_id={m['run_id']} | src_ver={m['source_delta_version']} "
            f"| compression={m['compression']} | sha256={m['model_sha256'][:12]}..."
        )
    print(f"  Checkpoint   : {'present' if report['checkpoint'] else 'none'} ({report['checkpoint_path']})")
    print(f"  Telemetry    : {report['telemetry_records']} JSONL records ({report['telemetry_jsonl']})")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config(args.config)
    from deltavram.pipeline.trainer import run_train

    result = run_train(cfg)
    print(f"Train complete: pipeline={cfg.pipeline_name} run_id={result.run_id}")
    print(
        f"  Source ver  : {result.manifest.source_delta_version} "
        f"| rows={result.rows_trained} | skipped={result.skipped_rows} | epochs={result.epochs}"
    )
    print(
        f"  Metrics     : train_loss={result.train_loss:.6f} "
        f"| val_loss={result.val_loss if result.val_loss is not None else 'n/a'} "
        f"| drift_mean={result.fp16_vs_packed_mean_abs_diff}"
    )
    print(f"  Artifact    : {result.model_path} (sha256={result.manifest.model_sha256[:12]}...)")
    print(f"  Manifest    : {result.manifest_path}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config(args.config)
    try:
        from deltavram.pipeline.scorer import run_score
    except ImportError as exc:
        raise NotImplementedError("scorer module not installed yet (Slice 3).") from exc
    run_score(cfg)
    return 0


def _cmd_init_config(args: argparse.Namespace) -> int:
    out = Path(args.output).expanduser().resolve()
    if out.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {out} (use --force)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_STARTER_YAML, encoding="utf-8")
    print(f"Wrote starter config to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deltavram",
        description="Zero-JVM Delta Lake to GPU VRAM training, packing, and incremental scoring CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect Delta table versions, manifest integrity, and telemetry.")
    p_status.add_argument("config", help="Path to pipeline.yaml")
    p_status.add_argument("--json", action="store_true", help="Output machine-readable JSON.")
    p_status.set_defaults(func=_cmd_status)

    p_train = sub.add_parser("train", help="Train/calibrate from Delta Lake and pack model + manifest.")
    p_train.add_argument("config", help="Path to pipeline.yaml")
    p_train.set_defaults(func=_cmd_train)

    p_score = sub.add_parser("score", help="Run incremental CDF or snapshot GPU scoring with atomic MERGE.")
    p_score.add_argument("config", help="Path to pipeline.yaml")
    p_score.set_defaults(func=_cmd_score)

    p_init = sub.add_parser("init-config", help="Write a starter pipeline.yaml file.")
    p_init.add_argument("output", nargs="?", default="pipeline.yaml", help="Destination YAML path.")
    p_init.add_argument("--force", action="store_true", help="Overwrite if the file exists.")
    p_init.set_defaults(func=_cmd_init_config)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigValidationError, FileNotFoundError, ManifestVerificationError, NotImplementedError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
