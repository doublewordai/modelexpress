# SPDX-License-Identifier: Apache-2.0

from unittest.mock import mock_open

import pytest
import torch

from modelexpress.engines.sglang import snapshot_weights as weights


@pytest.mark.parametrize(
    "filesystem, durable", [(b"xfs", True), (b"nfs4", True), (b"tmpfs", False)]
)
def test_store_requires_its_own_persistent_mount(monkeypatch, filesystem, durable):
    row = b"1 0 0:1 /sub /model\\040store rw - " + filesystem + b" dev rw\n"
    monkeypatch.setattr("builtins.open", mock_open(read_data=row))
    assert weights.is_store_mount("/model store") == durable
    assert not weights.is_store_mount("/model store/worker")


@pytest.fixture
def allocation(monkeypatch):
    region = torch.arange(32, dtype=torch.uint8)
    monkeypatch.setattr(weights, "_allocation", lambda addr, size, dev: region)
    monkeypatch.setattr(weights, "_CHUNK_BYTES", 8)
    return region


@pytest.mark.parametrize("pipelined", [False, True])
def test_disk_refill_repairs_incomplete_peer(pipelined, tmp_path, allocation):
    layout = [(4096, len(allocation))]
    expected = allocation.clone()
    manifest = weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=pipelined)
    # The peer only supplied the first chunk. The other chunks may include
    # padding and engine-private buffers outside the peer tensor catalogue.
    (tmp_path / manifest.digests[0][0]).unlink()
    allocation[8:].zero_()
    manifest.refill(layout, 0, from_peer=True)
    assert torch.equal(expected, allocation)
    with pytest.raises(RuntimeError, match="layout"):
        manifest.refill([(8192, len(allocation))], 0)


@pytest.mark.parametrize("pipelined", [False, True])
def test_corrupt_existing_chunk_prevents_capture_and_resume(
    pipelined, tmp_path, allocation
):
    layout = [(4096, len(allocation))]
    manifest = weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=pipelined)
    (tmp_path / manifest.digests[0][-1]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Damaged"):
        weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=pipelined)
    with pytest.raises(ValueError, match="Damaged"):
        manifest.refill(layout, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pipelined", [False, True])
def test_cuda_refill_keeps_captured_addresses(pipelined, tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "_CHUNK_BYTES", 4096)
    device = torch.cuda.current_device()
    values = torch.arange(2048, device=device)
    # Split into multiple extents, including one smaller than a chunk.
    layout = [(part.data_ptr(), part.nbytes) for part in values.split([64, 1984])]
    expected = values.clone()
    manifest = weights.SnapshotWeights.save(
        tmp_path, layout, device, pipelined=pipelined
    )
    values.zero_()
    manifest.refill(layout, device)
    assert torch.equal(expected, values)


def test_pipeline_drains_on_failure(tmp_path, allocation, monkeypatch):
    import threading

    layout = [(4096, len(allocation))]
    workers = []

    def fail_write(root, data):
        workers.append(threading.current_thread())
        raise OSError("disk full")

    monkeypatch.setattr(weights, "_store_chunk", fail_write)
    with pytest.raises(OSError, match="disk full"):
        weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=True)
    assert 1 <= len(workers) <= 2
    assert all(not worker.is_alive() for worker in workers)


def test_pipeline_rechecks_prepared_chunks(tmp_path, allocation):
    layout = [(4096, len(allocation))]
    earlier = weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=True)
    allocation[8] = 255
    final = weights.SnapshotWeights.save(tmp_path, layout, 0, pipelined=True)
    assert earlier.digests[0][1] != final.digests[0][1]
    assert earlier.digests[0][0] == final.digests[0][0]
    expected = allocation.clone()
    allocation.zero_()
    final.refill(layout, 0)
    assert torch.equal(allocation, expected)
