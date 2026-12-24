"""Owned random streams for runtime components and their snapshots."""

import torch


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
