from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from deltalake import DeltaTable, write_deltalake

from deltavram.pipeline.config import load_pipeline_config
from deltavram.pipeline.scorer import _to_pyarrow_table, run_score
from deltavram.pipeline.trainer import run_train


def _reset_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _make_feature_table(
    ids: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> pa.Table:
    dim = x.shape[1]
    feat_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(np.ascontiguousarray(x, dtype=np.float32).reshape(-1), type=pa.float32()),
        list_size=dim,
    )
    return pa.table(
        {
            "id": pa.array(ids.astype(np.int64), type=pa.int64()),
            "features": feat_arr,
            "label": pa.array(y.astype(np.float32), type=pa.float32()),
        }
    )


def _generate_v0_delta(
    src_path: Path,
    *,
    n_rows: int,
    dim: int,
    seed: int = 42,
    chunk_rows: int = 50_000,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    true_w = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim,)).astype(np.float32)

    batches: list[pa.RecordBatch] = []
    for start in range(0, n_rows, chunk_rows):
        count = min(chunk_rows, n_rows - start)
        x_chunk = rng.normal(0.0, 1.0, size=(count, dim)).astype(np.float32)
        y_chunk = (x_chunk @ true_w).astype(np.float32)
        ids_chunk = np.arange(start, start + count, dtype=np.int64)
        tbl_chunk = _make_feature_table(ids_chunk, x_chunk, y_chunk)
        batches.extend(tbl_chunk.to_batches())

    full_tbl = pa.Table.from_batches(batches)
    write_deltalake(
        str(src_path),
        full_tbl,
        mode="overwrite",
        configuration={"delta.enableChangeDataFeed": "true"},
    )
    return true_w


def _mutate_delta_for_cdf(
    src_path: Path,
    true_w: np.ndarray,
    *,
    base_rows: int,
    append_rows: int,
    bad_rows: int,
    update_rows: int,
    dim: int,
    seed: int = 99,
) -> None:
    rng = np.random.default_rng(seed)

    # v1: append valid new rows + injected NaN/Inf rows to exercise DLQ quarantine
    total_v1 = append_rows + bad_rows
    x_new = rng.normal(0.0, 1.0, size=(total_v1, dim)).astype(np.float32)
    y_new = (x_new @ true_w).astype(np.float32)
    for i in range(bad_rows):
        row_idx = append_rows + i
        x_new[row_idx, i % dim] = np.nan if i % 2 == 0 else np.inf
    ids_v1 = np.arange(base_rows, base_rows + total_v1, dtype=np.int64)
    write_deltalake(str(src_path), _make_feature_table(ids_v1, x_new, y_new), mode="append")

    # v2: MERGE update on existing rows
    if update_rows > 0:
        upd_ids = np.arange(0, min(update_rows, base_rows), dtype=np.int64)
        x_upd = rng.normal(0.25, 1.0, size=(len(upd_ids), dim)).astype(np.float32)
        y_upd = (x_upd @ true_w).astype(np.float32)
        (
            DeltaTable(str(src_path))
            .merge(
                source=_make_feature_table(upd_ids, x_upd, y_upd),
                predicate="t.id = s.id",
                source_alias="s",
                target_alias="t",
            )
            .when_matched_update_all()
            .execute()
        )


def _write_pipeline_yaml(
    cfg_path: Path,
    *,
    pipeline_name: str,
    artifact_dir: Path,
    source_table: Path,
    target_table: Path,
    dlq_table: Path,
    telemetry_jsonl: Path,
    feature_dim: int,
    hidden_dim: int,
    compression: str,
    rank: int,
    epochs: int,
    batch_size: int,
    commit_every_rows: int,
    device: str,
) -> Path:
    cfg_path.write_text(
        f"""pipeline_name: "{pipeline_name}"
artifact_dir: "{artifact_dir}"
data:
  source_table: "{source_table}"
  target_table: "{target_table}"
  dlq_table: "{dlq_table}"
  feature_dim: {feature_dim}
model:
  architecture: "mlp"
  hidden_dim: {hidden_dim}
  output_dim: 1
  compression: "{compression}"
  rank: {rank}
train:
  epochs: {epochs}
  batch_size: {batch_size}
  lr: 0.002
  max_drift_tol: 0.0
  device: "{device}"
score:
  mode: "cdf"
  batch_size: {batch_size}
  ring_slots: 3
  commit_every_rows: {commit_every_rows}
  quarantine_non_finite: true
  device: "{device}"
telemetry:
  jsonl_path: "{telemetry_jsonl}"
  sample_interval_ms: 50
  enabled: true
""",
        encoding="utf-8",
    )
    return cfg_path


def _fmt(val: float | None, spec: str = ".2f") -> str:
    if val is None:
        return "n/a"
    return format(val, spec)


def _extract_metrics(record: Any) -> dict[str, Any]:
    if record is None:
        return {}
    return {
        "mode": record.mode,
        "read_engine": record.read_engine,
        "rows": record.rows,
        "skipped_rows": record.skipped_rows,
        "wall_ms": round(record.wall_ms, 2),
        "rows_per_sec": round(record.rows_per_sec, 2),
        "peak_vram_mb": round(record.peak_vram_mb, 3),
        "avg_power_watts": record.avg_power_watts,
        "energy_joules": record.energy_joules,
        "rows_per_joule": record.rows_per_joule,
    }


def _print_summary_table(results: dict[str, dict[str, Any]]) -> None:
    print("\n=== DeltaVRAM E2E Scale Benchmark (FP16 vs. Subbit) ===")
    header = (
        f"{'Variant':<8} {'Stage':<15} {'Rows':>8} {'DLQ':>5} {'Wall(ms)':>10} "
        f"{'Rows/s':>11} {'PeakVRAM(MB)':>13} {'AvgW':>7} {'Joules':>8} {'Rows/J':>10}"
    )
    print(header)
    print("-" * len(header))
    for variant, info in results.items():
        for stage_key, label in (
            ("train", "train"),
            ("score_snapshot", "score_snapshot"),
            ("score_cdf", "score_cdf"),
        ):
            m = info[stage_key]
            print(
                f"{variant:<8} {label:<15} {m['rows']:>8d} {m['skipped_rows']:>5d} "
                f"{m['wall_ms']:>10.1f} {m['rows_per_sec']:>11.1f} "
                f"{m['peak_vram_mb']:>13.2f} {_fmt(m['avg_power_watts'], '.1f'):>7} "
                f"{_fmt(m['energy_joules'], '.2f'):>8} {_fmt(m['rows_per_joule'], '.1f'):>10}"
            )
    print("\n=== Model Artifact Comparison ===")
    for variant, info in results.items():
        size_kb = info["model_size_bytes"] / 1024.0
        print(
            f"  {variant:<8} | model.safetensors={size_kb:>8.2f} KB "
            f"| train_loss={info['train_loss']:.5f} "
            f"| mean_abs_drift={_fmt(info['mean_abs_drift'], '.5f')}"
        )
    if "fp16" in results and "subbit" in results:
        ratio = results["fp16"]["model_size_bytes"] / max(1, results["subbit"]["model_size_bytes"])
        print(f"  Weight artifact compression ratio (fp16 / subbit): {ratio:.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end scale benchmark for DeltaVRAM + subbit-runtime.")
    parser.add_argument("--rows", type=int, default=200_000, help="Initial v0 row count.")
    parser.add_argument("--cdf-append-rows", type=int, default=20_000, help="Valid rows appended in v1.")
    parser.add_argument("--bad-rows", type=int, default=50, help="NaN/Inf poison rows appended in v1.")
    parser.add_argument("--cdf-update-rows", type=int, default=5_000, help="Existing rows updated in v2.")
    parser.add_argument("--feature-dim", type=int, default=512, help="Input vector dimension.")
    parser.add_argument("--hidden-dim", type=int, default=2048, help="MLP hidden dimension.")
    parser.add_argument("--rank", type=int, default=64, help="Subbit factorization rank (multiple of 32).")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=2048, help="Training and scoring batch size.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--work-dir", default="/tmp/deltavram_bench_e2e", help="Scratch directory for Delta tables.")
    parser.add_argument("--skip-spark", action="store_true", help="Skip subbit-databricks Medallion ETL stage.")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    src_table = work_dir / "lake" / "features_delta"
    bronze_root = work_dir / "bronze_telemetry"
    telemetry_jsonl = bronze_root / "deltavram_stream_runs" / "runs.jsonl"
    lakehouse_root = work_dir / "lakehouse"

    has_subbit = importlib.util.find_spec("subbit") is not None
    variants = ["fp16", "subbit"] if has_subbit else ["fp16"]

    print(
        f"[Setup] Generating v0 Delta table: rows={args.rows:,}, dim={args.feature_dim}, "
        f"hidden={args.hidden_dim}, device={args.device}, variants={variants}"
    )
    t0 = time.perf_counter()
    true_w = _generate_v0_delta(src_table, n_rows=args.rows, dim=args.feature_dim)
    print(f"[Setup] Wrote v0 Delta table in {time.perf_counter() - t0:.2f}s")

    commit_every = max(args.rows, 65_536)
    configs: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}

    for variant in variants:
        cfg_path = _write_pipeline_yaml(
            work_dir / f"pipeline_{variant}.yaml",
            pipeline_name=f"e2e_bench_{variant}",
            artifact_dir=work_dir / "artifacts" / variant,
            source_table=src_table,
            target_table=work_dir / "lake" / f"predictions_{variant}_delta",
            dlq_table=work_dir / "lake" / f"dlq_{variant}_delta",
            telemetry_jsonl=telemetry_jsonl,
            feature_dim=args.feature_dim,
            hidden_dim=args.hidden_dim,
            compression=variant,
            rank=args.rank,
            epochs=args.epochs,
            batch_size=args.batch_size,
            commit_every_rows=commit_every,
            device=args.device,
        )
        configs[variant] = load_pipeline_config(cfg_path)
        results[variant] = {}

    # Phase 1 & 2: Train + Snapshot bootstrap on v0 for each variant
    for variant in variants:
        cfg = configs[variant]
        _reset_gpu_memory()
        print(f"\n[{variant}] Phase 1: train (v0, {args.rows:,} rows)...")
        tr = run_train(cfg)
        results[variant]["train"] = _extract_metrics(tr.telemetry_record)
        results[variant]["train_loss"] = tr.train_loss
        results[variant]["mean_abs_drift"] = tr.fp16_vs_packed_mean_abs_diff
        results[variant]["model_size_bytes"] = tr.model_path.stat().st_size

        _reset_gpu_memory()
        print(f"[{variant}] Phase 2: score snapshot bootstrap (v0, {args.rows:,} rows)...")
        sc_snap = run_score(cfg)
        assert sc_snap.effective_mode == "snapshot"
        assert sc_snap.rows_scored == args.rows
        results[variant]["score_snapshot"] = _extract_metrics(sc_snap.telemetry_record)

    # Phase 3: Mutate shared source table (v1 append + NaNs, v2 MERGE update)
    print(
        f"\n[Mutate] Appending v1 ({args.cdf_append_rows:,} valid + {args.bad_rows} NaN/Inf) "
        f"and updating v2 ({args.cdf_update_rows:,} rows via MERGE)..."
    )
    t_mut = time.perf_counter()
    _mutate_delta_for_cdf(
        src_table,
        true_w,
        base_rows=args.rows,
        append_rows=args.cdf_append_rows,
        bad_rows=args.bad_rows,
        update_rows=args.cdf_update_rows,
        dim=args.feature_dim,
    )
    print(f"[Mutate] Completed v1+v2 mutations in {time.perf_counter() - t_mut:.2f}s")

    # Phase 4: Incremental CDF score on v1..v2 for each variant
    expected_final_rows = args.rows + args.cdf_append_rows
    for variant in variants:
        cfg = configs[variant]
        _reset_gpu_memory()
        print(f"[{variant}] Phase 4: score incremental CDF (v1..v2)...")
        sc_cdf = run_score(cfg)
        assert sc_cdf.effective_mode == "cdf"
        assert sc_cdf.quarantined_rows == args.bad_rows
        results[variant]["score_cdf"] = _extract_metrics(sc_cdf.telemetry_record)

        # Verify exact target & DLQ counts
        target_tbl = _to_pyarrow_table(
            DeltaTable(cfg.data.target_table).to_pyarrow_table(engine="datafusion")
        )
        dlq_tbl = _to_pyarrow_table(
            DeltaTable(cfg.data.dlq_table).to_pyarrow_table(engine="datafusion")
        )
        assert target_tbl.num_rows == expected_final_rows, (
            f"{variant} expected {expected_final_rows} target rows, got {target_tbl.num_rows}"
        )
        assert dlq_tbl.num_rows == args.bad_rows, (
            f"{variant} expected {args.bad_rows} DLQ rows, got {dlq_tbl.num_rows}"
        )

    _print_summary_table(results)

    summary_path = work_dir / "benchmark_summary.json"
    summary_payload = {
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "params": vars(args),
        "results": results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON summary to {summary_path}")

    # Phase 5: Ingest emitted JSONL into subbit-databricks Medallion ETL
    has_medallion = (
        importlib.util.find_spec("subbit_databricks") is not None
        and importlib.util.find_spec("pyspark") is not None
    )
    if not args.skip_spark and has_medallion:
        from subbit_databricks.medallion_etl import create_local_delta_spark, run_medallion_pipeline

        print("\n[Medallion] Running subbit-databricks Bronze -> Silver -> Gold ETL...")
        spark = create_local_delta_spark(app_name="deltavram-scale-benchmark", threads=2)
        try:
            counts = run_medallion_pipeline(
                spark=spark,
                mode="local",
                bronze_root=bronze_root,
                lakehouse_root=lakehouse_root,
            )
            print("Medallion counts:", counts)
            print("\n--- gold_deltavram_run_summary ---")
            (
                spark.read.format("delta")
                .load(str(lakehouse_root / "gold" / "deltavram_run_summary"))
                .orderBy("pipeline_name", "mode")
                .show(truncate=False)
            )
        finally:
            spark.stop()


if __name__ == "__main__":
    main()
