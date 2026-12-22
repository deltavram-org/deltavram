"""
Vertical Slice 3 — deltavram Viability Gate Benchmark.

Runs two reproducible, hardware-verified benchmarks on the local GPU:
  1. 3-way throughput & memory comparison on a 50k-row x 512-d Delta table:
       - Arm A: Naive deltalake (full table load + pageable H2D + per-batch sync)
       - Arm B: deltavram (Zero-JVM streaming + GPU-side cast + prefetched pinned ring buffer)
       - Arm C: PySpark mapInArrow (isolated subprocess; Cold incl. JVM + Warm)
  2. Incremental CDF churn (1,000 inserts + 200 updates) vs. full-table rescore.
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from deltalake import DeltaTable, write_deltalake

from deltavram import CheckpointStore, DeltaVRAMStream, arrow_vector_column_to_numpy


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _make_spark_compatible_vector_table(ids: np.ndarray, vectors: np.ndarray) -> pa.Table:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    n_rows, dim = vectors.shape
    offsets = pa.array(np.arange(0, (n_rows + 1) * dim, dim, dtype=np.int32))
    values = pa.array(vectors.reshape(-1))
    list_col = pa.ListArray.from_arrays(offsets, values)
    return pa.table({"id": pa.array(ids, type=pa.int64()), "features": list_col})


def _build_mlp_weights(in_dim: int, hidden_dim: int, out_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    w1 = torch.randn(in_dim, hidden_dim, device="cuda:0", dtype=torch.float16) * 0.02
    w2 = torch.randn(hidden_dim, out_dim, device="cuda:0", dtype=torch.float16) * 0.02
    return w1, w2


def _make_consumer(w1: torch.Tensor, w2: torch.Tensor):
    def _mlp(x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ w1) @ w2

    return _mlp


def _bench_naive_deltalake(
    table_uri: Path,
    *,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    batch_size: int,
) -> dict:
    w1, w2 = _build_mlp_weights(in_dim, hidden_dim, out_dim)
    mlp = _make_consumer(w1, w2)

    _ = mlp(torch.zeros((batch_size, in_dim), device="cuda:0", dtype=torch.float16))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tbl = DeltaTable(str(table_uri)).to_pyarrow_table(
        columns=["id", "features"],
        engine="datafusion",
    )
    feats_all = arrow_vector_column_to_numpy(tbl.column("features"), expected_dim=in_dim)
    n_rows = feats_all.shape[0]

    outputs_host: list[np.ndarray] = []
    for start in range(0, n_rows, batch_size):
        chunk = feats_all[start : start + batch_size]
        x = torch.from_numpy(chunk).to("cuda:0", dtype=torch.float16, non_blocking=False)
        out = mlp(x)
        outputs_host.append(out.cpu().numpy())
        torch.cuda.synchronize()
        del x, out

    wall_ms = (time.perf_counter() - t0) * 1e3
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6

    del tbl, feats_all, outputs_host, w1, w2
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": "Naive deltalake + PyTorch sync",
        "rows": n_rows,
        "wall_ms": round(wall_ms, 2),
        "rows_per_sec": round(n_rows / (wall_ms / 1e3), 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "process_peak_rss_mb": round(_rss_mb(), 1),
    }


def _bench_deltavram(
    table_uri: Path,
    *,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    batch_size: int,
) -> tuple[dict, dict]:
    w1, w2 = _build_mlp_weights(in_dim, hidden_dim, out_dim)
    mlp = _make_consumer(w1, w2)

    _ = mlp(torch.zeros((batch_size, in_dim), device="cuda:0", dtype=torch.float16))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    with DeltaVRAMStream(
        table_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=batch_size,
        in_dtype=torch.float16,
        num_slots=3,
        prefetch_batches=3,
    ) as stream:
        # Cold call (includes one-time cudaHostAlloc pinned ring allocation)
        cold_stats = stream.stream_snapshot(
            mlp,
            out_shape=(out_dim,),
            out_dtype=torch.float16,
            sink_uri=None,
        )
        cold_vram_mb = torch.cuda.max_memory_allocated() / 1e6

        # Warm call (reuses pre-allocated pinned ring + streams)
        torch.cuda.reset_peak_memory_stats()
        warm_stats = stream.stream_snapshot(
            mlp,
            out_shape=(out_dim,),
            out_dtype=torch.float16,
            sink_uri=None,
        )
        warm_vram_mb = torch.cuda.max_memory_allocated() / 1e6

    del w1, w2
    gc.collect()
    torch.cuda.empty_cache()

    cold_res = {
        "arm": "deltavram (Cold Ring Alloc)",
        "rows": cold_stats.rows_committed,
        "wall_ms": round(cold_stats.wall_ms, 2),
        "rows_per_sec": round(cold_stats.rows_committed / (cold_stats.wall_ms / 1e3), 1),
        "peak_vram_mb": round(cold_vram_mb, 2),
    }
    warm_res = {
        "arm": "deltavram (Warm Reusable Ring)",
        "rows": warm_stats.rows_committed,
        "wall_ms": round(warm_stats.wall_ms, 2),
        "rows_per_sec": round(warm_stats.rows_committed / (warm_stats.wall_ms / 1e3), 1),
        "peak_vram_mb": round(warm_vram_mb, 2),
    }
    return cold_res, warm_res


def _run_spark_worker(
    table_uri: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    batch_size: int,
) -> None:
    try:
        from delta import configure_spark_with_delta_pip
        from pyspark.sql import SparkSession
    except Exception as exc:
        print("SPARK_JSON:" + json.dumps({"status": "skipped", "error": f"{type(exc).__name__}: {exc}"}))
        return

    t_cold0 = time.perf_counter()
    builder = (
        SparkSession.builder.appName("deltavram-viability-bench")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", str(batch_size))
        .config("spark.ui.enabled", "false")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    def _score_arrow_iter(batches):
        w1, w2 = _build_mlp_weights(in_dim, hidden_dim, out_dim)
        for rb in batches:
            if rb.num_rows == 0:
                continue
            feats_np = arrow_vector_column_to_numpy(rb.column("features"), expected_dim=in_dim)
            x = torch.from_numpy(np.array(feats_np, copy=True)).to(
                "cuda:0", dtype=torch.float16, non_blocking=False
            )
            out = (torch.relu(x @ w1) @ w2).float().cpu().numpy()
            torch.cuda.synchronize()

            n_r, d_out = out.shape
            offsets = pa.array(np.arange(0, (n_r + 1) * d_out, d_out, dtype=np.int32))
            scores_col = pa.ListArray.from_arrays(offsets, pa.array(out.reshape(-1)))
            yield pa.RecordBatch.from_arrays(
                [rb.column("id"), scores_col],
                names=["id", "scores"],
            )

    out_schema = "id long, scores array<float>"
    df = spark.read.format("delta").load(table_uri).select("id", "features")

    df.mapInArrow(_score_arrow_iter, schema=out_schema).write.format("noop").mode("overwrite").save()
    cold_ms = (time.perf_counter() - t_cold0) * 1e3

    t_warm0 = time.perf_counter()
    df.mapInArrow(_score_arrow_iter, schema=out_schema).write.format("noop").mode("overwrite").save()
    warm_ms = (time.perf_counter() - t_warm0) * 1e3

    n_rows = df.count()
    spark.stop()

    print(
        "SPARK_JSON:"
        + json.dumps(
            {
                "status": "ok",
                "rows": n_rows,
                "cold_ms": round(cold_ms, 2),
                "warm_ms": round(warm_ms, 2),
                "cold_rows_per_sec": round(n_rows / (cold_ms / 1e3), 1),
                "warm_rows_per_sec": round(n_rows / (warm_ms / 1e3), 1),
            }
        )
    )


def _bench_spark_subprocess(
    table_uri: Path,
    *,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    batch_size: int,
) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--spark-worker",
        "--table-uri",
        str(table_uri),
        "--in-dim",
        str(in_dim),
        "--hidden-dim",
        str(hidden_dim),
        "--out-dim",
        str(out_dim),
        "--batch-size",
        str(batch_size),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in proc.stdout.splitlines():
        if line.startswith("SPARK_JSON:"):
            return json.loads(line.removeprefix("SPARK_JSON:"))
    err = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
    return {"status": "error", "error": " | ".join(err)}


def _bench_incremental_cdf_vs_rescore(
    src_uri: Path,
    work_dir: Path,
    *,
    base_rows: int,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    batch_size: int,
    new_inserts: int = 1000,
    num_updates: int = 200,
) -> dict:
    rng = np.random.default_rng(2026)
    w1, w2 = _build_mlp_weights(in_dim, hidden_dim, out_dim)
    mlp = _make_consumer(w1, w2)

    sink_cdf = work_dir / "sink_cdf"
    sink_full = work_dir / "sink_full"
    ckpt_path = work_dir / "cdf_ckpt.json"

    # Pin watermark to the ACTUAL latest base version (fixes multi-chunk setup bug)
    base_version = DeltaTable(str(src_uri)).version()

    dummy_scores = np.zeros((base_rows, out_dim), dtype=np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(
        pa.array(dummy_scores.reshape(-1)),
        list_size=out_dim,
    )
    write_deltalake(
        str(sink_cdf),
        pa.table({"id": pa.array(np.arange(base_rows, dtype=np.int64)), "scores": fsl}),
        mode="overwrite",
    )
    CheckpointStore(ckpt_path).save(
        mode="cdf",
        table_uri=str(src_uri),
        delta_version=base_version,
        rows_committed=base_rows,
        cdf_next_version=base_version + 1,
    )

    # Apply realistic incremental churn: inserts + updates
    ins_ids = np.arange(base_rows, base_rows + new_inserts, dtype=np.int64)
    ins_feats = rng.standard_normal((new_inserts, in_dim)).astype(np.float32)
    write_deltalake(str(src_uri), _make_spark_compatible_vector_table(ins_ids, ins_feats), mode="append")

    upd_ids = np.arange(0, num_updates, dtype=np.int64)
    upd_feats = rng.standard_normal((num_updates, in_dim)).astype(np.float32) * 2.0
    (
        DeltaTable(str(src_uri))
        .merge(
            source=_make_spark_compatible_vector_table(upd_ids, upd_feats),
            predicate="t.id = s.id",
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .execute()
    )

    with DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=batch_size,
        in_dtype=torch.float16,
        num_slots=3,
    ) as stream:
        # 1. Incremental CDF + 1 buffered Atomic MERGE
        cdf_stats = stream.stream_cdf(
            mlp,
            out_shape=(out_dim,),
            out_dtype=torch.float16,
            sink_uri=sink_cdf,
            out_col="scores",
            sink_mode="merge",
            commit_every_rows=65_536,
            checkpoint_path=ckpt_path,
        )

        # 2. Full snapshot rescore (also using buffered 65k commit for fair comparison)
        full_stats = stream.stream_snapshot(
            mlp,
            out_shape=(out_dim,),
            out_dtype=torch.float16,
            sink_uri=sink_full,
            out_col="scores",
            sink_mode="append",
            commit_every_rows=65_536,
        )

    cdf_final_rows = DeltaTable(str(sink_cdf)).to_pyarrow_table(columns=["id"], engine="datafusion").num_rows
    expected_rows = base_rows + new_inserts
    assert cdf_final_rows == expected_rows, f"Expected {expected_rows} rows in CDF sink, got {cdf_final_rows}"

    return {
        "total_table_rows": expected_rows,
        "changed_rows": cdf_stats.rows_committed,
        "skipped_preimages": cdf_stats.skipped_rows,
        "cdf_commits": cdf_stats.batches_committed,
        "cdf_merge_ms": round(cdf_stats.wall_ms, 2),
        "full_rescore_ms": round(full_stats.wall_ms, 2),
        "cdf_speedup": round(full_stats.wall_ms / cdf_stats.wall_ms, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="deltavram Viability Gate Benchmark")
    parser.add_argument("--rows", type=int, default=50_000, help="Base Delta table rows")
    parser.add_argument("--in-dim", type=int, default=512, help="Feature vector width")
    parser.add_argument("--hidden-dim", type=int, default=1024, help="MLP hidden width")
    parser.add_argument("--out-dim", type=int, default=128, help="Output vector width")
    parser.add_argument("--batch-size", type=int, default=2048, help="Streaming batch size")
    parser.add_argument("--skip-spark", action="store_true", help="Skip PySpark mapInArrow subprocess")
    parser.add_argument("--spark-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--table-uri", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.spark_worker:
        _run_spark_worker(args.table_uri, args.in_dim, args.hidden_dim, args.out_dim, args.batch_size)
        return

    assert torch.cuda.is_available(), "CUDA GPU required for viability benchmark"
    gpu_name = torch.cuda.get_device_properties(0).name
    dataset_mb = (args.rows * args.in_dim * 4) / 1e6

    print(f"=== deltavram Viability Gate Benchmark ({gpu_name}) ===")
    print(
        f"Dataset: {args.rows:,} rows x {args.in_dim}-d FP32 ({dataset_mb:.1f} MB) | "
        f"Model: FP16 MLP {args.in_dim}->{args.hidden_dim}->{args.out_dim} | batch_size={args.batch_size}"
    )

    with tempfile.TemporaryDirectory(prefix="deltavram_bench_") as tmp:
        work_dir = Path(tmp)
        src_uri = work_dir / "delta_source"

        t_gen0 = time.perf_counter()
        rng = np.random.default_rng(1234)
        chunk_rows = 25_000
        for start in range(0, args.rows, chunk_rows):
            n = min(chunk_rows, args.rows - start)
            ids = np.arange(start, start + n, dtype=np.int64)
            feats = rng.standard_normal((n, args.in_dim)).astype(np.float32)
            tbl = _make_spark_compatible_vector_table(ids, feats)
            write_deltalake(
                str(src_uri),
                tbl,
                mode="error" if start == 0 else "append",
                configuration={"delta.enableChangeDataFeed": "true"} if start == 0 else None,
            )
            del ids, feats, tbl
        print(f"Created Delta source table in {(time.perf_counter() - t_gen0):.2f}s\n")

        res_naive = _bench_naive_deltalake(
            src_uri,
            in_dim=args.in_dim,
            hidden_dim=args.hidden_dim,
            out_dim=args.out_dim,
            batch_size=args.batch_size,
        )
        res_dv_cold, res_dv_warm = _bench_deltavram(
            src_uri,
            in_dim=args.in_dim,
            hidden_dim=args.hidden_dim,
            out_dim=args.out_dim,
            batch_size=args.batch_size,
        )
        res_spark = (
            {"status": "skipped", "error": "--skip-spark"}
            if args.skip_spark
            else _bench_spark_subprocess(
                src_uri,
                in_dim=args.in_dim,
                hidden_dim=args.hidden_dim,
                out_dim=args.out_dim,
                batch_size=args.batch_size,
            )
        )

        print("--- Benchmark 1: Full-Table Delta -> GPU MLP + D2H (No Disk Sink) ---")
        print(
            f"  Arm A  | {res_naive['arm']:<34} | {res_naive['wall_ms']:8.2f} ms | "
            f"{res_naive['rows_per_sec']:10,.1f} rows/s | peak VRAM: {res_naive['peak_vram_mb']:6.2f} MB"
        )
        print(
            f"  Arm B1 | {res_dv_cold['arm']:<34} | {res_dv_cold['wall_ms']:8.2f} ms | "
            f"{res_dv_cold['rows_per_sec']:10,.1f} rows/s | peak VRAM: {res_dv_cold['peak_vram_mb']:6.2f} MB"
        )
        print(
            f"  Arm B2 | {res_dv_warm['arm']:<34} | {res_dv_warm['wall_ms']:8.2f} ms | "
            f"{res_dv_warm['rows_per_sec']:10,.1f} rows/s | peak VRAM: {res_dv_warm['peak_vram_mb']:6.2f} MB"
        )
        print(
            f"  => deltavram vs Naive deltalake: "
            f"{res_naive['wall_ms'] / res_dv_cold['wall_ms']:.2f}x (cold) | "
            f"{res_naive['wall_ms'] / res_dv_warm['wall_ms']:.2f}x (warm)"
        )

        if res_spark.get("status") == "ok":
            print(
                f"  Arm C  | {'PySpark mapInArrow (Cold+JVM)':<34} | {res_spark['cold_ms']:8.2f} ms | "
                f"{res_spark['cold_rows_per_sec']:10,.1f} rows/s"
            )
            print(
                f"  Arm C  | {'PySpark mapInArrow (Warm)':<34} | {res_spark['warm_ms']:8.2f} ms | "
                f"{res_spark['warm_rows_per_sec']:10,.1f} rows/s"
            )
            print(
                f"  => deltavram (warm) vs PySpark: "
                f"{res_spark['cold_ms'] / res_dv_warm['wall_ms']:.2f}x (cold) | "
                f"{res_spark['warm_ms'] / res_dv_warm['wall_ms']:.2f}x (warm)"
            )
        else:
            print(f"  Arm C  | PySpark mapInArrow: {res_spark.get('status')} ({res_spark.get('error')})")

        print("\n--- Benchmark 2: Incremental CDF Churn (1,000 inserts + 200 updates) ---")
        res_cdf = _bench_incremental_cdf_vs_rescore(
            src_uri,
            work_dir,
            base_rows=args.rows,
            in_dim=args.in_dim,
            hidden_dim=args.hidden_dim,
            out_dim=args.out_dim,
            batch_size=args.batch_size,
        )
        print(
            f"  Full Snapshot Rescore ({res_cdf['total_table_rows']:,} rows -> sink) : "
            f"{res_cdf['full_rescore_ms']:8.2f} ms"
        )
        print(
            f"  deltavram CDF + MERGE ({res_cdf['changed_rows']:,} changed, "
            f"{res_cdf['skipped_preimages']} preimage skipped, {res_cdf['cdf_commits']} commit) : "
            f"{res_cdf['cdf_merge_ms']:8.2f} ms"
        )
        print(f"  => Incremental CDF speedup vs Full Rescore: {res_cdf['cdf_speedup']:.2f}x")


if __name__ == "__main__":
    main()
