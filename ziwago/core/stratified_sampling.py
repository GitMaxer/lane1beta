"""Experimental active-weight sampling; not enabled in plasticity."""
import torch

from ziwago.core.synapse import _gather_logical_flat


@torch.no_grad()
def stratified_active_sample(values, mask, *, budget, seed=42):
    """Sample uniformly within strata of active-element rank.

    Two passes over bounded chunks avoid materializing all active indices.
    A local CPU generator leaves global RNG untouched. The caller must keep
    values and mask unchanged throughout the scan.
    """
    if type(budget) is not int or budget <= 0:
        raise ValueError("budget must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative 63-bit integer")
    if values.numel() != mask.numel() or values.device != mask.device:
        raise ValueError("incompatible values and mask")
    values, mask = values.detach(), mask.detach()
    n = values.numel()
    count = int(torch.count_nonzero(mask).item())
    k = min(count, budget)
    if not k:
        return values.new_empty((0,))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(k, dtype=torch.int64)
    # Integer boundaries partition active ranks without overlap.
    lo = ranks * count // k
    hi = (ranks + 1) * count // k
    offsets = (torch.rand(k, generator=rng, dtype=torch.float64) * (hi-lo)).long()
    targets = lo + offsets
    parts = []
    seen = cursor = 0
    for start in range(0, n, budget):
        indices = torch.arange(start, min(n, start+budget), device=mask.device)
        active = indices[_gather_logical_flat(mask, indices).bool()]
        end = seen + active.numel()
        stop = int(torch.searchsorted(targets, end).item())
        if stop > cursor:
            local = (targets[cursor:stop] - seen).to(mask.device)
            parts.append(_gather_logical_flat(values, active.index_select(0, local)).abs())
        seen, cursor = end, stop
    if seen != count or cursor != k:
        raise RuntimeError("mask changed during sampling")
    return torch.cat(parts)
