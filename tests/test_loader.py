"""Hardware-verified tests for Vertical Slice 4A (DeltaVRAMLoader: DLPack, DDP sharding, OOM guard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from deltalake import write_deltalake

from deltavram import DeltaVRAMLoader, VRAMBatch

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def _write_labeled_delta(
    uri: Path,
    n_rows: int,
    dim: int,
    *,
    num_files: int = 1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = np.arange(n_rows, dtype=np.int64)
    feats = rng.standard_normal((n_rows, dim)).astype(np.float32)
    labels = (ids % 10).astype(np.int64)

    chunk = (n_rows + num_files - 1) // num_files
    for idx, start in enumerate(range(0, n_rows, chunk)):
        end = min(n_rows, start + chunk)
        sub_f = np.ascontiguousarray(feats[start:end])
        fsl = pa.FixedSizeListArray.from_arrays(pa.array(sub_f.reshape(-1)), list_size=dim)
        tbl = pa.table(
            {
                "id": pa.array(ids[start:end], type=pa.int64()),
                "features": fsl,
                "label": pa.array(labels[start:end], type=pa.int64()),
            }
        )
        write_deltalake(str(uri), tbl, mode="error" if idx == 0 else "append")

    return ids, feats, labels


@CUDA_REQUIRED
def test_loader_multi_epoch_parity_and_zero_copy_dlpack(tmp_path: Path) -> None:
    uri = tmp_path / "train_delta"
    ids, feats, labels = _write_labeled_delta(uri, n_rows=1300, dim=64, num_files=3)

    with DeltaVRAMLoader(
        uri,
        feature_col="features",
        feature_dim=64,
        label_col="label",
        id_col="id",
        batch_size=256,
        dtype=torch.float16,
        num_slots=3,
    ) as loader:
        assert len(loader) == 6
        epoch_id_orders: list[np.ndarray] = []

        for epoch in range(2):
            loader.set_epoch(epoch)
            seen_ids: list[np.ndarray] = []
            seen_feats: list[np.ndarray] = []
            seen_labels: list[np.ndarray] = []

            for batch in loader:
                assert batch.features.is_cuda
                assert batch.features.dtype == torch.float16
                assert batch.labels is not None and batch.labels.is_cuda
                assert batch.labels.dtype == torch.int64

                # Verify true zero-copy DLPack protocol directly on VRAMBatch
                dl_tensor = torch.from_dlpack(batch)
                assert dl_tensor.data_ptr() == batch.features.data_ptr()
                assert dl_tensor.shape == batch.features.shape

                seen_ids.append(batch.ids.copy())
                seen_feats.append(batch.features.float().cpu().numpy())
                seen_labels.append(batch.labels.cpu().numpy())

            got_ids = np.concatenate(seen_ids)
            got_feats = np.concatenate(seen_feats, axis=0)
            got_labels = np.concatenate(seen_labels)
            epoch_id_orders.append(got_ids)

            # Align by ID since Delta Lake stores Parquet files as an unordered UUID set
            order = np.argsort(got_ids)
            np.testing.assert_array_equal(got_ids[order], ids)
            np.testing.assert_array_equal(got_labels[order], labels)
            np.testing.assert_allclose(got_feats[order], feats, rtol=1e-2, atol=1e-2)

        # Unshuffled epochs must produce identical deterministic order
        np.testing.assert_array_equal(epoch_id_orders[0], epoch_id_orders[1])


@CUDA_REQUIRED
@pytest.mark.parametrize("num_files", [1, 5])
def test_loader_deterministic_ddp_sharding(tmp_path: Path, num_files: int) -> None:
    """
    DDP sharding must cover 100% of rows with 0 duplicates on both 1-file and multi-file
    Delta tables, and guarantee identical batch counts across all ranks when drop_last=True.
    """
    uri = tmp_path / f"ddp_{num_files}f"
    n_rows = 1050
    _write_labeled_delta(uri, n_rows=n_rows, dim=32, num_files=num_files)

    world_size = 4

    # 1. drop_last=False: disjoint union == 100% of rows
    rank_ids: list[np.ndarray] = []
    for r in range(world_size):
        with DeltaVRAMLoader(
            uri,
            feature_col="features",
            feature_dim=32,
            id_col="id",
            batch_size=100,
            rank=r,
            world_size=world_size,
            drop_last=False,
        ) as loader:
            ids_r = np.concatenate([b.ids for b in loader])
            rank_ids.append(ids_r)

    combined = np.sort(np.concatenate(rank_ids))
    assert len(combined) == n_rows
    np.testing.assert_array_equal(combined, np.arange(n_rows, dtype=np.int64))

    # 2. drop_last=True + shuffle=True: identical lockstep batch counts, zero overlap, reproducible epochs
    def _collect_epoch(epoch: int) -> tuple[list[int], list[np.ndarray]]:
        counts: list[int] = []
        per_rank: list[np.ndarray] = []
        for r in range(world_size):
            with DeltaVRAMLoader(
                uri,
                feature_col="features",
                feature_dim=32,
                id_col="id",
                batch_size=64,
                rank=r,
                world_size=world_size,
                drop_last=True,
                shuffle=True,
                seed=77,
            ) as loader:
                loader.set_epoch(epoch)
                batches = list(loader)
                counts.append(len(batches))
                assert len(batches) == len(loader)
                per_rank.append(np.concatenate([b.ids for b in batches]))
        return counts, per_rank

    counts_e0, ids_e0 = _collect_epoch(0)
    counts_e0_repeat, ids_e0_repeat = _collect_epoch(0)
    counts_e1, ids_e1 = _collect_epoch(1)

    assert len(set(counts_e0)) == 1 and counts_e0[0] == 4
    assert len(np.unique(np.concatenate(ids_e0))) == 4 * 4 * 64
    for a, b in zip(ids_e0, ids_e0_repeat):
        np.testing.assert_array_equal(a, b)
    assert any(not np.array_equal(a, b) for a, b in zip(ids_e0, ids_e1))


@CUDA_REQUIRED
def test_loader_proactive_and_reactive_oom_guard(tmp_path: Path) -> None:
    uri = tmp_path / "oom_delta"
    n_rows, dim = 640, 256
    ids, feats, _ = _write_labeled_delta(uri, n_rows=n_rows, dim=dim, num_files=2)

    # 1. Proactive VRAM budget guard: 256 rows * 256 * 4B * 3 slots = 786 KB; cap at 300 KB -> forces halving to 64
    with DeltaVRAMLoader(
        uri,
        feature_col="features",
        feature_dim=dim,
        batch_size=256,
        max_vram_bytes=300_000,
        num_slots=3,
    ) as capped_loader:
        assert capped_loader.effective_batch_size == 64
        assert capped_loader.oom_stats.proactive_reductions == 2

    # 2. Reactive OOM guard: start at batch_size=256, trigger simulated CUDA OOM whenever batch_size > 64
    weight = torch.randn(dim, 16, device="cuda:0", dtype=torch.float16)
    seen_ids: list[np.ndarray] = []
    seen_out: list[np.ndarray] = []
    yielded_sizes: list[int] = []

    def _oom_prone_step(b: VRAMBatch) -> tuple[np.ndarray, np.ndarray]:
        if b.batch_size > 64:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM for batch > 64")
        out = (b.features @ weight).float().cpu().numpy()
        return b.ids.copy(), out

    with DeltaVRAMLoader(
        uri,
        feature_col="features",
        feature_dim=dim,
        id_col="id",
        batch_size=256,
        min_batch_size=16,
        dtype=torch.float16,
        num_slots=3,
    ) as loader:
        for batch in loader:
            yielded_sizes.append(batch.batch_size)
            micro_results = loader.step_with_oom_guard(batch, _oom_prone_step)
            for m_ids, m_out in micro_results:
                seen_ids.append(m_ids)
                seen_out.append(m_out)

        print(f"\n[OOM GUARD] stats={loader.oom_stats}, yielded_sizes={yielded_sizes}")
        assert loader.effective_batch_size == 64
        assert loader.oom_stats.oom_events >= 2
        assert yielded_sizes[0] == 256
        assert all(sz <= 64 for sz in yielded_sizes[1:])

    got_ids = np.concatenate(seen_ids)
    got_out = np.concatenate(seen_out, axis=0)
    order = np.argsort(got_ids)
    np.testing.assert_array_equal(got_ids[order], ids)
    ref_out = (torch.from_numpy(feats).to("cuda:0", dtype=torch.float16) @ weight).float().cpu().numpy()
    np.testing.assert_allclose(got_out[order], ref_out, rtol=1e-2, atol=1e-2)


@CUDA_REQUIRED
def test_loader_constant_vram_across_many_batches(tmp_path: Path) -> None:
    uri = tmp_path / "flat_vram_delta"
    _write_labeled_delta(uri, n_rows=10_000, dim=256, num_files=4)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    total_seen = 0
    with DeltaVRAMLoader(
        uri,
        feature_col="features",
        feature_dim=256,
        batch_size=256,
        dtype=torch.float16,
        num_slots=3,
    ) as loader:
        for batch in loader:
            total_seen += batch.batch_size
            _ = batch.features.sum()

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    print(f"\n[LOADER VRAM] 10,000 rows (10.2 MB) peak VRAM allocated: {peak_mb:.2f} MB")
    assert total_seen == 10_000
    assert peak_mb < 32.0
