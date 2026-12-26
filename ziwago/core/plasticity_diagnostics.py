"""Offline structural-mask comparison; no mutation or release authority."""
import math
import torch


@torch.no_grad()
def compare_plasticity_thresholds(values, mask, reference_threshold, candidate_threshold):
    """Compare the native absolute-weight >= threshold selection rule."""
    if values.shape != mask.shape or values.device != mask.device:
        raise ValueError("values and mask must have matching shape and device")
    if not values.is_floating_point() or mask.dtype != torch.bool:
        raise ValueError("floating weights and boolean mask required")
    if any(not math.isfinite(t) or t < 0 for t in (reference_threshold, candidate_threshold)):
        raise ValueError("thresholds must be finite and nonnegative")
    weights = values.detach().abs()
    if not bool(torch.isfinite(weights[mask]).all()):
        raise ValueError("active weights must be finite")
    reference = mask & (weights >= reference_threshold)
    candidate = mask & (weights >= candidate_threshold)
    retained = reference & candidate
    lost = reference & ~candidate
    added = candidate & ~reference
    def count(x):
        return int(torch.count_nonzero(x).item())
    nr, nc, nt, nl, na = map(count, (reference, candidate, retained, lost, added))
    union = nr + nc - nt
    mass = float(weights[reference].double().sum().item())
    lost_mass = float(weights[lost].double().sum().item())
    if not math.isfinite(mass) or not math.isfinite(lost_mass):
        raise ValueError("absolute weight mass overflow")
    return dict(active_count=count(mask), reference_count=nr, candidate_count=nc,
                retained_count=nt, lost_count=nl, added_count=na,
                jaccard=nt/union if union else 1.0,
                recall=nt/nr if nr else None,
                precision=nt/nc if nc else None,
                lost_absolute_weight=lost_mass,
                lost_weight_fraction=lost_mass/mass if mass else None,
                threshold_error=abs(reference_threshold-candidate_threshold),
                masks_match=nl == 0 and na == 0,
                diagnosis_only=True, release_permitted=False)
