"""Detached CPU-only bounded readinto experiment for strict disk rollback.

This is NOT a replacement for Flat's transaction, cache, or backup metadata. A
disposable caller may compare this function with the pinned stock private helper.
No monkeypatch outside the explicit test context; no runtime import from Flat.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict

import torch
from ziwago.organism import flat

# Keep the original callable for explicit unsupported-path fallback, including
# inside an isolated test that substitutes the candidate at the actual seam.
_STOCK_RESTORE = flat._restore_runtime_tensor_backup
_PIN = "4aa429014f4a06ddc96b5140081389e98d477b6b"


def buffer_capacity(tensor: torch.Tensor) -> int | None:
    """Return max logical chunk byte count if safe for bounded synchronous CPU.

    Stock chunking, including oversized noncontiguous rows, is not changed.
    Empty/unusual/device tensors use stock; no asynchronous host-buffer reuse.
    """
    if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu"
            or tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg()
            or tensor.numel() == 0):
        return None
    limit = flat._EVALUATION_BACKUP_CHUNK_BYTES
    size = tensor.element_size()
    if type(limit) is not int or limit < size:
        return None
    chunk_elements = max(1, limit // size)
    if tensor.ndim == 0:
        capacity = size
    elif tensor.is_contiguous():
        capacity = min(tensor.numel(), chunk_elements) * size
    else:
        row_elements = math.prod(tensor.shape[1:]) if tensor.ndim > 1 else 1
        rows_per_chunk = max(1, chunk_elements // max(1, row_elements))
        capacity = min(tensor.shape[0], rows_per_chunk) * row_elements * size
    return capacity if 0 < capacity <= limit else None


def restore_readinto(
    tensor: torch.Tensor, backup_path: Path, backup: Dict[str, object]
) -> None:
    """Same two-pass authenticated restore; one private bounded byte buffer.

    Retains whole-image preflight, immediate per-chunk recheck and independent
    target readback. A later second-pass failure may follow earlier writes,
    just like stock; the enclosing *unchanged* transaction handles failure.
    This is no general untrusted-stream, concurrent-copy, or GPU contract.
    """
    capacity = buffer_capacity(tensor)
    if capacity is None:
        return _STOCK_RESTORE(tensor, backup_path, backup)
    if tuple(tensor.shape) != tuple(backup["shape"]) or tensor.dtype != backup["dtype"]:
        raise RuntimeError("runtime tensor changed shape or dtype during evaluation")
    digests = backup.get("chunk_sha256")
    if not isinstance(digests, tuple):
        raise RuntimeError("missing disk backup before-image digest")
    offset = int(backup["offset"])
    buffer = bytearray(capacity)

    def read_verified_chunk(stream, chunk, index):
        n = int(chunk.numel() * tensor.element_size())
        if not 0 < n <= capacity:
            raise RuntimeError("disk rollback chunk exceeded bounded CPU buffer")
        view = memoryview(buffer)[:n]
        # Use the same exact length condition as stock; do not zero-fill,
        # ignore shorts, or accumulate stale bytes after malformed input.
        got = stream.readinto(view)
        if got != n:
            raise RuntimeError("truncated disk backup for runtime tensor")
        if index >= len(digests) or hashlib.sha256(view).digest() != digests[index]:
            raise RuntimeError("disk backup before-image digest mismatch")
        return view

    with backup_path.open("rb") as stream:
        stream.seek(offset)
        count = 0
        for index, (_, target_chunk) in enumerate(flat._runtime_tensor_chunks(tensor)):
            read_verified_chunk(stream, target_chunk, index)
            count += 1
        if count != len(digests):
            raise RuntimeError("disk backup before-image chunk count mismatch")
        stream.seek(offset)
        for index, (_, target_chunk) in enumerate(flat._runtime_tensor_chunks(tensor)):
            raw = read_verified_chunk(stream, target_chunk, index)
            source = torch.frombuffer(raw, dtype=torch.uint8).view(tensor.dtype)
            source = source.reshape(target_chunk.shape)
            with torch.no_grad():
                target_chunk.copy_(source.to(device=tensor.device))
            if not flat._runtime_tensor_bytes_equal(target_chunk.detach().to(device="cpu"), source):
                raise RuntimeError("disk-backed runtime tensor rollback verification failed")
            # No asynchronous device transfer or outstanding view: only now
            # may the next read overwrite the buffer.
            del source, raw
