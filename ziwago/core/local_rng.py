"""Owned random streams for runtime components and their snapshots."""

import hashlib

import torch


def derive_noise_seed(root_seed: int, *path: str) -> int:
    """Version 1 domain-separated seed derivation, independent of Python hash.

    Stable semantic paths are required; never use object IDs or construction
    order. Distinct paths are not a mathematical guarantee of independent RNGs.
    """
    if type(root_seed) is not int or not 0 <= root_seed < 2**64:
        raise ValueError("root_seed must be an unsigned 64-bit integer")
    if not path or any(not isinstance(p, str) or not p for p in path):
        raise ValueError("path must contain nonempty strings")
    digest = hashlib.sha256(b"ziwago/noise-seed/v1\x00")
    digest.update(root_seed.to_bytes(8, "big"))
    for part in path:
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return int.from_bytes(digest.digest()[:8], "big")


def configure_noise_stream(owner, root_seed: int, *path: str) -> int:
    """Opt in before the first draw; never silently reset a live stream.

    Callers must persist the resulting _noise_seed using their existing
    snapshot contract and configure only during quiescent initialization.
    """
    seed = derive_noise_seed(root_seed, *path)
    if getattr(owner, "_noise_streams", None):
        raise RuntimeError("Cannot reconfigure initialized noise streams")
    owner._noise_seed = seed
    return seed


def generator_for(owner, device):
    """Return a per-owner, per-device stream; legacy owners may use the default RNG."""
    seed = getattr(owner, "_noise_seed", None)
    if seed is None:
        return None
    streams = getattr(owner, "_noise_streams", None)
    if streams is None:
        streams = owner._noise_streams = {}
    device = torch.device(device)
    key = str(device)
    if key not in streams:
        streams[key] = torch.Generator(device=device).manual_seed(int(seed))
    return streams[key]


def randn_like(reference, owner):
    return torch.randn(reference.shape, dtype=reference.dtype, device=reference.device,
                       generator=generator_for(owner, reference.device))
