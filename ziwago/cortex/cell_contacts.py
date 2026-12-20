"""Sparse direct-FF contact evidence before the synaptic clock advances."""
from __future__ import annotations

import torch

from ..core.synapse import SPARSE_INPUT_THRESHOLD


@torch.no_grad()
def spike_contacts(x, spikes, weight, drive, gate=None):
    """Return original row IDs and signed summands of the measured positive FF drive.

    One utterance only. The weight argument must be the effective matrix used
    by drive(), before utilization and short-term gain are advanced. A spike
    driven solely by other currents grants no direct-FF evidence.
    """
    if (x.ndim != 2 or x.shape[0] != 1 or spikes.ndim != 2 or spikes.shape[0] != 1
            or drive.shape != spikes.shape or weight.shape != (spikes.shape[1], x.shape[1])
            or not x.is_floating_point() or not weight.is_floating_point()
            or any(t.device != x.device for t in (spikes, weight, drive))
            or not all(t.isfinite().all() for t in (x, spikes, drive))):
        raise ValueError("Invalid single-utterance FF evidence")
    mask = x.abs() > SPARSE_INPUT_THRESHOLD
    admitted = (spikes > 0) & (drive > 0)
    if gate is not None:
        pre, post = gate
        if (pre.shape != x.shape or post.shape != spikes.shape or pre.dtype != torch.bool
                or post.dtype != torch.bool or pre.device != x.device or post.device != x.device
                or (admitted & ~post).any()):
            raise ValueError("Inconsistent FF transmission gate")
        mask = mask & pre
    indices = admitted[0].nonzero().flatten()
    values = weight.index_select(0, indices) * x.masked_fill(~mask, 0)
    # Compare against the actual matmul, allowing only rounding accumulation.
    error = (values.sum(1) - drive[0, indices]).abs()
    budget = torch.finfo(values.dtype).eps * x.shape[1] * values.abs().sum(1)
    if not values.isfinite().all() or (error > budget).any():
        raise ValueError("Contact summands do not reproduce the observed FF drive")
    return indices, values
