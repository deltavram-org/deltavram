"""Hardware-verified tests for Vertical Slice 2 (Zero-JVM Delta + CDF + Crash Recovery)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import DeltaTable, write_deltalake

from deltavram import (
    CheckpointStore,
    DeltaVRAMStream,
    arrow_vector_column_to_numpy,
)

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _make_vector_table(ids: np.ndarray, vectors: np.ndarray) -> pa.Table:
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), list_size=vectors.shape[1])
    return pa.table({"id": pa.array(ids, type=pa.int64()), "features": fsl})


def test_arrow_vector_extraction_respects_slice_offsets() -> None:
    """Sliced FixedSizeList and variable ListArray must honor Arrow offsets without corruption."""
    raw = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)

    # 1. FixedSizeListArray sliced from row 7..15
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(raw.reshape(-1)), list_size=4)
    fsl_slice = fsl.slice(7, 8)
    got_fsl = arrow_vector_column_to_numpy(fsl_slice, expected_dim=4)
    np.testing.assert_array_equal(got_fsl, raw[7:15])

    # 2. Variable ListArray (Spark ARRAY<FLOAT> style) sliced from row 5..12
    var_list = pa.array([row.tolist() for row in raw], type=pa.list_(pa.float32()))
    var_slice = var_list.slice(5, 7)
    got_var = arrow_vector_column_to_numpy(var_slice, expected_dim=4)
    np.testing.assert_array_equal(got_var, raw[5:12])


@CUDA_REQUIRED
def test_snapshot_stream_end_to_end_and_numerical_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    torch.manual_seed(123)

    n_rows, in_dim, out_dim = 2500, 256, 64
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, in_dim)).astype(np.float32)

    src_uri = tmp_path / "delta_src"
    sink_uri = tmp_path / "delta_sink"
    write_deltalake(str(src_uri), _make_vector_table(ids, feats), mode="error")

    weight = torch.randn(in_dim, out_dim, device="cuda:0", dtype=torch.float16)

    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=512,
        in_dtype=torch.float16,
        num_slots=3,
    )
    stats = stream.stream_snapshot(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        out_dtype=torch.float16,
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="append",
    )

    print(f"\n[SNAPSHOT] {stats}")
    assert stats.rows_committed == n_rows
    assert stats.batches_committed == 5

    # Verify sink Delta table matches direct PyTorch GPU execution row-for-row
    sink_tbl = DeltaTable(str(sink_uri)).to_pyarrow_table(engine="datafusion").sort_by("id")
    got_ids = sink_tbl.column("id").to_numpy()
    got_scores = arrow_vector_column_to_numpy(sink_tbl.column("scores"), expected_dim=out_dim)

    np.testing.assert_array_equal(got_ids, ids)
    ref_scores = (torch.from_numpy(feats).to("cuda:0", dtype=torch.float16) @ weight).float().cpu().numpy()
    np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-2, atol=1e-2)


@CUDA_REQUIRED
def test_snapshot_crash_recovery_zero_duplicates(tmp_path: Path) -> None:
    """Simulate mid-stream crash after 2 batches, resume from checkpoint, verify zero duplicates."""
    rng = np.random.default_rng(7)
    torch.manual_seed(7)

    n_rows, in_dim, out_dim = 2200, 128, 32
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, in_dim)).astype(np.float32)

    src_uri = tmp_path / "src_crash"
    sink_uri = tmp_path / "sink_crash"
    ckpt_path = tmp_path / "ckpt" / "snapshot_state.json"
    write_deltalake(str(src_uri), _make_vector_table(ids, feats), mode="error")

    weight = torch.randn(in_dim, out_dim, device="cuda:0", dtype=torch.float16)
    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        batch_size=512,
    )

    def _simulate_preemption(batch_idx: int, total_rows: int) -> None:
        if batch_idx == 2:
            raise RuntimeError("Simulated spot-GPU preemption after 2 batches")

    with pytest.raises(RuntimeError, match="Simulated spot-GPU preemption"):
        stream.stream_snapshot(
            lambda x: x @ weight,
            out_shape=(out_dim,),
            sink_uri=sink_uri,
            out_col="scores",
            sink_mode="merge",
            checkpoint_path=ckpt_path,
            on_batch_committed=_simulate_preemption,
        )

    ckpt = CheckpointStore(ckpt_path).load()
    assert ckpt is not None
    assert ckpt.rows_committed == 1024

    # Resume cleanly from checkpoint
    resumed_stats = stream.stream_snapshot(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="merge",
        checkpoint_path=ckpt_path,
    )
    print(f"\n[CRASH RECOVERY] {resumed_stats}")
    assert resumed_stats.skipped_rows == 1024
    assert resumed_stats.rows_committed == n_rows - 1024

    sink_tbl = DeltaTable(str(sink_uri)).to_pyarrow_table(engine="datafusion").sort_by("id")
    got_ids = sink_tbl.column("id").to_numpy()
    got_scores = arrow_vector_column_to_numpy(sink_tbl.column("scores"), expected_dim=out_dim)

    assert len(got_ids) == n_rows
    np.testing.assert_array_equal(got_ids, ids)
    ref_scores = (torch.from_numpy(feats).to("cuda:0", dtype=torch.float16) @ weight).float().cpu().numpy()
    np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-2, atol=1e-2)


@CUDA_REQUIRED
def test_incremental_cdf_streaming_and_atomic_merge(tmp_path: Path) -> None:
    """
    End-to-end incremental Change Data Feed test:
    v0 (1000 inserts) -> no-op poll -> v1 (500 inserts) + v2 (10 updates) -> atomic MERGE sink.
    """
    rng = np.random.default_rng(99)
    torch.manual_seed(99)

    in_dim, out_dim = 128, 32
    src_uri = tmp_path / "src_cdf"
    sink_uri = tmp_path / "sink_cdf"
    ckpt_path = tmp_path / "ckpt" / "cdf_state.json"

    # Version 0: initial 1,000 rows with CDF enabled
    ids_v0 = np.arange(0, 1000, dtype=np.int64)
    feats_v0 = rng.standard_normal((1000, in_dim)).astype(np.float32)
    write_deltalake(
        str(src_uri),
        _make_vector_table(ids_v0, feats_v0),
        mode="error",
        configuration={"delta.enableChangeDataFeed": "true"},
    )

    weight = torch.randn(in_dim, out_dim, device="cuda:0", dtype=torch.float16)
    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        batch_size=256,
    )

    # 1. Initial CDF run processes version 0 (1,000 rows)
    s0 = stream.stream_cdf(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="merge",
        checkpoint_path=ckpt_path,
    )
    print(f"\n[CDF v0] {s0}")
    assert s0.rows_committed == 1000
    assert s0.end_version == 0

    # 2. Polling again with no new commits must be a 0-row no-op
    s_noop = stream.stream_cdf(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="merge",
        checkpoint_path=ckpt_path,
    )
    assert s_noop.rows_committed == 0
    assert s_noop.batches_committed == 0

    # 3. Version 1: append 500 new rows
    ids_v1 = np.arange(1000, 1500, dtype=np.int64)
    feats_v1 = rng.standard_normal((500, in_dim)).astype(np.float32)
    write_deltalake(str(src_uri), _make_vector_table(ids_v1, feats_v1), mode="append")

    # 4. Version 2: update 10 existing rows (ids 0..9) via Delta MERGE
    ids_upd = np.arange(0, 10, dtype=np.int64)
    feats_upd = rng.standard_normal((10, in_dim)).astype(np.float32) * 3.0
    (
        DeltaTable(str(src_uri))
        .merge(
            source=_make_vector_table(ids_upd, feats_upd),
            predicate="t.id = s.id",
            source_alias="s",
            target_alias="t",
        )
        .when_matched_update_all()
        .execute()
    )

    # 5. Incremental CDF run must process ONLY the 500 inserts + 10 update_postimage rows (skipping update_preimage)
    s12 = stream.stream_cdf(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="merge",
        checkpoint_path=ckpt_path,
    )
    print(f"[CDF v1..v2] {s12}")
    assert s12.start_version == 1
    assert s12.end_version == 2
    assert s12.rows_committed == 510
    assert s12.skipped_rows == 10  # 10 update_preimage rows skipped

    # 6. Verify sink has 1,500 unique rows and ids 0..9 match the UPDATED features
    sink_tbl = DeltaTable(str(sink_uri)).to_pyarrow_table(engine="datafusion").sort_by("id")
    got_ids = sink_tbl.column("id").to_numpy()
    got_scores = arrow_vector_column_to_numpy(sink_tbl.column("scores"), expected_dim=out_dim)

    assert len(got_ids) == 1500
    np.testing.assert_array_equal(got_ids, np.arange(1500, dtype=np.int64))

    expected_feats = np.vstack([feats_v0, feats_v1])
    expected_feats[:10] = feats_upd
    ref_scores = (
        torch.from_numpy(expected_feats).to("cuda:0", dtype=torch.float16) @ weight
    ).float().cpu().numpy()
    np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-2, atol=1e-2)
