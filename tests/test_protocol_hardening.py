"""Hardware-verified tests for Delta Deletion Vectors & Column Mapping protocol hardening."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import DeltaTable, write_deltalake
from deltalake.exceptions import DeltaProtocolError

from deltavram import DeltaVRAMLoader, DeltaVRAMStream, arrow_vector_column_to_numpy

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _make_table(ids: np.ndarray, feats: np.ndarray, labels: np.ndarray | None = None) -> pa.Table:
    feats = np.ascontiguousarray(feats, dtype=np.float32)
    fsl = pa.FixedSizeListArray.from_arrays(pa.array(feats.reshape(-1)), list_size=feats.shape[1])
    data: dict[str, pa.Array] = {
        "id": pa.array(ids, type=pa.int64()),
        "features": fsl,
    }
    if labels is not None:
        data["label"] = pa.array(labels, type=pa.int64())
    return pa.table(data)


@CUDA_REQUIRED
def test_deletion_vectors_auto_fallback_stream_and_loader(tmp_path: Path) -> None:
    """
    Deletion Vector tables must auto-fallback from pyarrow_dataset -> datafusion,
    exclude logically deleted rows in both DeltaVRAMStream and DeltaVRAMLoader,
    and raise DeltaProtocolError if engine='pyarrow' is forced.
    """
    rng = np.random.default_rng(11)
    torch.manual_seed(11)

    n_rows, in_dim, out_dim = 1000, 64, 16
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, in_dim)).astype(np.float32)
    labels = (ids % 4).astype(np.int64)

    src_uri = tmp_path / "dv_src"
    sink_uri = tmp_path / "dv_sink"
    write_deltalake(
        str(src_uri),
        _make_table(ids, feats, labels),
        mode="error",
        configuration={"delta.enableDeletionVectors": "true"},
    )
    # Logically delete 200 rows via Deletion Vector (no full Parquet rewrite)
    DeltaTable(str(src_uri)).delete("id < 200")

    expected_ids = ids[200:]
    expected_feats = feats[200:]
    weight = torch.randn(in_dim, out_dim, device="cuda:0", dtype=torch.float16)

    # 1. Strict engine='pyarrow' must raise DeltaProtocolError
    with pytest.raises(DeltaProtocolError):
        DeltaVRAMLoader(
            src_uri,
            feature_col="features",
            feature_dim=in_dim,
            engine="pyarrow",
        )

    # 2. DeltaVRAMStream auto-fallback -> datafusion + exact parity on 800 surviving rows
    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=256,
        engine="auto",
    )
    stats = stream.stream_snapshot(
        lambda x: x @ weight,
        out_shape=(out_dim,),
        sink_uri=sink_uri,
        out_col="scores",
        sink_mode="append",
    )
    assert stats.read_engine == "datafusion"
    assert stats.rows_committed == 800

    sink_tbl = DeltaTable(str(sink_uri)).to_pyarrow_table(engine="datafusion").sort_by("id")
    np.testing.assert_array_equal(sink_tbl.column("id").to_numpy(), expected_ids)
    got_scores = arrow_vector_column_to_numpy(sink_tbl.column("scores"), expected_dim=out_dim)
    ref_scores = (
        torch.from_numpy(expected_feats).to("cuda:0", dtype=torch.float16) @ weight
    ).float().cpu().numpy()
    np.testing.assert_allclose(got_scores, ref_scores, rtol=1e-2, atol=1e-2)

    # 3. DeltaVRAMLoader auto-fallback + deterministic 2-rank DDP sharding on surviving rows
    rank_ids: list[np.ndarray] = []
    for r in range(2):
        with DeltaVRAMLoader(
            src_uri,
            feature_col="features",
            feature_dim=in_dim,
            label_col="label",
            id_col="id",
            batch_size=128,
            rank=r,
            world_size=2,
            engine="auto",
        ) as loader:
            assert loader.read_engine == "datafusion"
            assert loader.total_rows == 800
            rank_ids.append(np.concatenate([b.ids for b in loader]))

    combined = np.sort(np.concatenate(rank_ids))
    np.testing.assert_array_equal(combined, expected_ids)


@CUDA_REQUIRED
def test_column_mapping_auto_fallback_stream_and_loader(tmp_path: Path) -> None:
    """Column-mapped Delta tables (`delta.columnMapping.mode='name'`) must read cleanly via auto fallback."""
    rng = np.random.default_rng(22)
    torch.manual_seed(22)

    n_rows, in_dim, out_dim = 600, 64, 16
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, in_dim)).astype(np.float32)

    src_uri = tmp_path / "cm_src"
    write_deltalake(
        str(src_uri),
        _make_table(ids, feats),
        mode="error",
        configuration={"delta.columnMapping.mode": "name"},
    )

    weight = torch.randn(in_dim, out_dim, device="cuda:0", dtype=torch.float16)

    # 1. DeltaVRAMStream
    stream = DeltaVRAMStream(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=256,
    )
    stats = stream.stream_snapshot(lambda x: x @ weight, out_shape=(out_dim,))
    assert stats.read_engine == "datafusion"
    assert stats.rows_committed == n_rows

    # 2. DeltaVRAMLoader
    with DeltaVRAMLoader(
        src_uri,
        feature_col="features",
        feature_dim=in_dim,
        id_col="id",
        batch_size=200,
    ) as loader:
        assert loader.read_engine == "datafusion"
        got_ids = np.concatenate([b.ids for b in loader])
        np.testing.assert_array_equal(np.sort(got_ids), ids)
