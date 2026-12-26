"""Offline budget selection by empirical agreement, not confidence bounds."""
import math
import torch

from ziwago.core.stratified_sampling import stratified_active_sample
from ziwago.core.synapse import _gather_logical_flat


@torch.no_grad()
def assess_quantile_budget(values, mask, *, budgets=(256, 4096, 250000),
                           qs=(.5, .9, .95), seeds=(0, 1, 2, 3),
                           atol=1e-4, rtol=.01):
    budgets, qs, seeds = tuple(budgets), tuple(qs), tuple(seeds)
    if not budgets or any(type(b) is not int or b <= 0 for b in budgets) or any(a >= b for a,b in zip(budgets,budgets[1:])):
        raise ValueError("budgets must be strictly increasing positive integers")
    if len(seeds) < 2 or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("at least two distinct valid seeds required")
    if not qs or any(not math.isfinite(q) or not 0 <= q <= 1 for q in qs):
        raise ValueError("invalid quantiles")
    if any(not math.isfinite(t) or t < 0 for t in (atol, rtol)):
        raise ValueError("invalid tolerances")
    if values.numel() != mask.numel() or values.device != mask.device:
        raise ValueError("incompatible values and mask")
    if values.dtype not in (torch.float32, torch.float64):
        raise ValueError("float32 or float64 weights required")
    count = int(torch.count_nonzero(mask).item())
    report = dict(active_count=count, history=[], recommended_budget=None,
                  status="empty" if not count else "unresolved",
                  diagnosis_only=True, release_permitted=False)
    if not count:
        return report
    # This is an offline evidence check. Reject a bad active population even
    # if every tested seed happens to miss the bad weight. Bound temporary
    # gathers rather than materializing all active weights.
    scan_chunk = min(250000, max(budgets))
    for start in range(0, values.numel(), scan_chunk):
        idx = torch.arange(start, min(values.numel(), start+scan_chunk),
                           device=values.device)
        local_mask = _gather_logical_flat(mask.detach(), idx).bool()
        active = _gather_logical_flat(values.detach(), idx[local_mask])
        if not bool(torch.isfinite(active).all()):
            raise ValueError("nonfinite active weight")
    levels = torch.tensor(qs, dtype=values.dtype, device=values.device)
    previous = None
    for budget in budgets:
        estimates = torch.stack([torch.quantile(stratified_active_sample(
            values, mask, budget=budget, seed=s), levels) for s in seeds])
        if not bool(torch.isfinite(estimates).all()):
            raise ValueError("nonfinite quantile estimate")
        # Absolute-weight quantiles are nonnegative; scaling keeps the mean
        # finite even when individually finite FP32/FP64 estimates are huge.
        scale = estimates.amax(dim=0)
        divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
        center = (estimates / divisor).mean(dim=0) * divisor
        spread = scale-estimates.amin(dim=0)
        tolerance = atol + rtol*center.abs()
        if not bool(torch.isfinite(center).all() and torch.isfinite(tolerance).all()):
            raise ValueError("nonfinite budget comparison")
        drift = None if previous is None else (center-previous).abs()
        stable = bool((spread <= tolerance).all()) and drift is not None and bool((drift <= tolerance).all())
        report["history"].append(dict(budget=budget, effective_budget=min(count,budget),
            estimate=center.tolist(), spread=spread.tolist(),
            drift=None if drift is None else drift.tolist(), stable=stable))
        if budget >= count or stable:
            report.update(recommended_budget=min(count,budget),
                          status="exact_population" if budget >= count else "empirically_stable")
            break
        previous = center
    return report
