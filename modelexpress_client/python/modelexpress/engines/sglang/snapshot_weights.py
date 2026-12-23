"""Durable, content-addressed backing for the allocations in one paused CUDA rank."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

_CHUNK_BYTES = 16 << 20


def is_store_mount(root):
    """Recognise an exact Linux mount, including a PVC bind on the root filesystem."""
    if root == "/" or os.path.realpath(root) != root:
        return False
    encoded = os.fsencode(root)
    with open("/proc/self/mountinfo", "rb") as mounts:
        for line in mounts:
            path = line.split(b" ", 5)[4]
            path = re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m[1], 8)]), path)
            if path == encoded:
                filesystem = line.split(b" - ", 1)[1].split(b" ", 1)[0]
                return filesystem not in (b"tmpfs", b"ramfs", b"overlay")
    return False


class _CudaBytes:
    def __init__(self, address, size):
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


def _allocation(address, size, device):
    return torch.as_tensor(
        _CudaBytes(address, size), device=torch.device("cuda", device)
    )


def _verified_chunk(path, size, digest):
    with path.open("rb") as stream:
        data = bytearray(size)
        if stream.readinto(data) != size or stream.read(1):
            raise ValueError(f"Damaged snapshot weight chunk {path.name}")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Damaged snapshot weight chunk {path.name}")
    return data


def _store_chunk(root, data):
    digest = hashlib.sha256(data).hexdigest()
    path = root / digest
    if path.exists():
        _verified_chunk(path, len(data), digest)
    else:
        with tempfile.NamedTemporaryFile(dir=root) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                _verified_chunk(path, len(data), digest)
    return digest


def _pipeline(enabled):
    # Only the calling rank may touch CUDA. Join all I/O before CRIU or
    # resuming generation, including after a failing read, digest or copy.
    return ThreadPoolExecutor(max_workers=1) if enabled else nullcontext()


@dataclass(frozen=True)
class SnapshotWeights:
    root: Path
    extents: tuple
    digests: tuple
    pipelined: bool = False

    @classmethod
    def save(cls, root, extents, device, *, pipelined=False):
        root = Path(root)
        extents = tuple(extents)
        if not root.is_absolute() or not root.is_dir() or not extents:
            raise ValueError(
                "Snapshot weights require a mounted absolute store and live extents"
            )
        # Keep I/O in flight across small allocations. Each future belongs
        # to one extent and completes in the original chunk order.
        digests = []
        pending = deque()
        with _pipeline(pipelined) as io:
            for address, size in extents:
                region = _allocation(address, size, device)
                saved = []
                digests.append(saved)
                for chunk in region.split(_CHUNK_BYTES):
                    if len(pending) == 2:
                        target, job = pending.popleft()
                        target.append(job.result())
                    data = memoryview(chunk.cpu().numpy())
                    if io is None:
                        saved.append(_store_chunk(root, data))
                    else:
                        pending.append((saved, io.submit(_store_chunk, root, data)))
            for target, job in pending:
                target.append(job.result())
        directory = os.open(root, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return cls(root, extents, tuple(map(tuple, digests)), pipelined)

    def validate_extents(self, extents):
        if tuple(extents) != self.extents:
            raise RuntimeError("Weight allocation layout changed since capture")

    def refill(self, extents, device, *, from_peer=False):
        self.validate_extents(extents)
        pending = deque()
        with _pipeline(self.pipelined) as io:
            for (address, size), digests in zip(
                self.extents, self.digests, strict=True
            ):
                region = _allocation(address, size, device)
                for chunk, digest in zip(
                    region.split(_CHUNK_BYTES), digests, strict=True
                ):
                    if (
                        from_peer
                        and hashlib.sha256(memoryview(chunk.cpu().numpy())).hexdigest()
                        == digest
                    ):
                        continue
                    path = self.root / digest
                    if io is None:
                        data = _verified_chunk(path, chunk.numel(), digest)
                        chunk.copy_(torch.frombuffer(data, dtype=torch.uint8))
                        continue
                    job = io.submit(_verified_chunk, path, chunk.numel(), digest)
                    pending.append((chunk, job))
                    if len(pending) == 2:
                        _copy_verified(*pending.popleft())
            for target, job in pending:
                _copy_verified(target, job)


def _copy_verified(target, job):
    target.copy_(torch.frombuffer(job.result(), dtype=torch.uint8))
