"""Versioned bounded-input wrapper for the unchanged frozen VOI shadow.

No historical policy/source change. Advisory-only inference quote, not hard
CPU/byte/energy cost or HKB/native authorization. Exact authorized artifacts
only, no arbitrary provider calls. Use the prior buffer with existing parity
to avoid verify-path-then-reopen race; caller owns local serialization.
"""
import io
import os
import stat
from hashlib import sha256
try:
    from .frozen_voi_shadow import suggest as _suggest
except ImportError:
    from frozen_voi_shadow import suggest as _suggest

POLICY_BYTES=2776
POLICY_SHA='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
PRIOR_GZIP_BYTES=9015
PRIOR_GZIP_SHA='6b0274504d104ea0b4eae497cdc0453e7ab93abb947fa3aeb3318f3880cc1eb2'


def _read_exact(path,size,digest):
    # Reject named pipes/devices/overlarge files before byte hashing. Optional
    # POSIX nonblocking/nofollow flags prevent FIFO/symlink open where supported.
    # This is bounded file input, not a sandbox or hard elapsed-time claim.
    flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NONBLOCK',0)|getattr(os,'O_NOFOLLOW',0)
    fd=os.open(path,flags)
    try:
        info=os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size!=size:
            raise ValueError('exact regular frozen artifact length required')
        with os.fdopen(fd,'rb',closefd=False) as f:
            raw=f.read(size+1)
        if len(raw)!=size:
            raise ValueError('exact frozen artifact length required')
        if sha256(raw).hexdigest()!=digest:
            raise ValueError('exact frozen artifact hash required')
        return raw
    finally:
        os.close(fd)


def load_frozen_guarded(path):
    """Read only the exact frozen policy bytes with bounded input."""
    return _read_exact(path,POLICY_BYTES,POLICY_SHA)


def suggest_guarded(features,policy_bytes):
    """Original shadow outputs, after constant exact-length preflight."""
    if type(policy_bytes) is not bytes or len(policy_bytes)!=POLICY_BYTES:
        raise ValueError('exact frozen policy length required')
    # Original suggest independently hashes, parses and validates feature menu.
    return _suggest(features,policy_bytes)


def verified_prior_buffer(path):
    """Exact prior gzip copied once; pass this buffer to existing parity().
    Its known bytes hash is checked before any gzip decoding; no reread from
    an untrusted path. Caller must not mutate returned local buffer.
    """
    return io.BytesIO(_read_exact(path,PRIOR_GZIP_BYTES,PRIOR_GZIP_SHA))


def call_verified_prior_parity(parity_fn,reference,prior_path,champion,table):
    """Optional wrapper for authorized existing parity call, unchanged logic.
    External callable explicitly supplied by integration owner.
    """
    if not callable(parity_fn):raise ValueError('explicit existing parity callable required')
    with verified_prior_buffer(prior_path) as f:
        return parity_fn(reference,f,champion,table)
