"""Detached, bounded exact-byte transport for trusted non-mmap checkpoints.

This is a candidate for issue #38, NOT a Flat loader patch. It neither owns
nor mutates a native organism. A hash authenticates content only when the
expected digest comes from a separately trusted manifest.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import hmac
import os
from pathlib import Path
import stat
import tempfile


class CheckpointTransportError(ValueError):
    """Source admission or exact-byte transport failed before parsing."""


def _validate(expected_sha256, max_bytes):
    if (type(expected_sha256) is not str or len(expected_sha256) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256)):
        raise CheckpointTransportError("expected_sha256 must be 64 hex characters")
    if type(max_bytes) is not int or max_bytes < 1:
        raise CheckpointTransportError("positive explicit max_bytes required")


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def verified_checkpoint_stream(path, expected_sha256, *, max_bytes, snapshot_dir=None):
    """Yield a seekable disk-backed stream containing the bytes just hashed.

    Never reopen the input pathname after validation. The input must be a
    regular file (final symlinks are refused); open with no-follow/nonblocking
    flags where supported. The size cap also applies during copying. The
    private temporary file is cleaned on every exit, including parser failure.
    No mmap, retained/adopted tensors, or preloaded-payload claims are made.
    """
    _validate(expected_sha256, max_bytes)
    path = Path(path)
    fd = None
    try:
        listed = path.lstat()
        if not stat.S_ISREG(listed.st_mode):
            raise CheckpointTransportError("checkpoint source must be a regular file, not a symlink")
        if not 0 < listed.st_size <= max_bytes:
            raise CheckpointTransportError("checkpoint size exceeds explicit budget or is empty")
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        fd = os.open(path, flags)
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _identity(opened) != _identity(listed):
            raise CheckpointTransportError("checkpoint source changed before opening")
        source = os.fdopen(fd, "rb")
        fd = None  # source owns it now
    except OSError as exc:
        raise CheckpointTransportError("cannot admit checkpoint source") from exc
    finally:
        if fd is not None:
            os.close(fd)

    # Keep only a fixed-size chunk in memory; require a caller-selected
    # writable scratch volume if the default temporary directory is unsuitable.
    with source, tempfile.TemporaryFile(mode="w+b", dir=snapshot_dir) as snapshot:
        digest = hashlib.sha256()
        total = 0
        while chunk := source.read(min(1024 * 1024, max_bytes - total + 1)):
            total += len(chunk)
            if total > max_bytes:
                raise CheckpointTransportError("checkpoint grew beyond explicit budget")
            digest.update(chunk)
            snapshot.write(chunk)
        after = os.fstat(source.fileno())
        if total != opened.st_size or _identity(after) != _identity(opened):
            raise CheckpointTransportError("checkpoint source changed during snapshot")
        if not hmac.compare_digest(digest.hexdigest(), expected_sha256.lower()):
            raise CheckpointTransportError("checkpoint SHA-256 mismatch before parsing")
        snapshot.flush()
        snapshot.seek(0)
        yield snapshot


def load_verified_cpu_checkpoint(path, expected_sha256, *, max_bytes, snapshot_dir=None):
    """Parse only the verified stream with Torch's weights-only CPU parser.

    File-byte budget is not an allocation/ZIP-expansion bound; use external
    process/resource limits for untrusted or oversized payloads. Canonical
    Flat schema/owner validation and transactional restore remain separate.
    """
    import torch

    with verified_checkpoint_stream(path, expected_sha256,
                                    max_bytes=max_bytes, snapshot_dir=snapshot_dir) as stream:
        payload = torch.load(stream, map_location="cpu", weights_only=True, mmap=False)
    if not isinstance(payload, dict):
        raise CheckpointTransportError("checkpoint payload must be a mapping")
    return payload
