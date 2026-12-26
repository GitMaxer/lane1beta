"""Offline geometry of aligned counterfactual feature pairs.

Distances are descriptive, not evidence of semantic competence or causal
information loss. No runtime hooks, training, or acceptance authority.
"""
from collections.abc import Mapping
import math

import torch


@torch.no_grad()
def analyze_representation_layers(
    layers: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    relative_tolerance: float = 1e-6,
    max_rank_elements: int = 2_000_000,
) -> dict:
    """Analyze aligned left/right rows at each named layer.

    Caller must establish pair identity and semantic contrast independently.
    Rank is computed on centered, pooled features; effective rank uses
    entropy of normalized singular values. Oversized rank jobs are skipped.
    """
    if not layers:
        raise ValueError("At least one layer is required")
    if not math.isfinite(relative_tolerance) or relative_tolerance < 0:
        raise ValueError("Invalid relative tolerance")
    if type(max_rank_elements) is not int or max_rank_elements < 1:
        raise ValueError("Invalid rank budget")
    reports = {}
    count = None
    for name, (left, right) in layers.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Layer names must be nonempty strings")
        if (left.ndim != 2 or left.shape != right.shape
                or min(left.shape) < 1 or left.device != right.device
                or not left.is_floating_point() or not right.is_floating_point()):
            raise ValueError(f"Invalid feature pair at {name}")
        if count is None:
            count = left.shape[0]
        if left.shape[0] != count:
            raise ValueError("All layers must contain the same aligned pairs")
        a, b = left.detach().double(), right.detach().double()
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"Nonfinite features at {name}")
        # Distances are per-pair relative quantities. Global scaling can
        # underflow an otherwise well-resolved small pair in a mixed-scale
        # layer; keep the pooled features separate for the rank estimate.
        row_scale = torch.maximum(a.abs().amax(dim=1, keepdim=True),
                                  b.abs().amax(dim=1, keepdim=True))
        row_divisor = torch.where(row_scale > 0, row_scale, torch.ones_like(row_scale))
        ar, br = a / row_divisor, b / row_divisor
        difference = (ar - br).abs()
        difference_scale = difference.amax(dim=1, keepdim=True)
        difference_divisor = torch.where(
            difference_scale > 0, difference_scale, torch.ones_like(difference_scale))
        distance = ((difference / difference_divisor).norm(dim=1)
                    * difference_scale.squeeze(1))
        denominator = ar.norm(dim=1) + br.norm(dim=1)
        relative = distance / torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        exact = (left == right).all(dim=1)
        rank = None
        if 2 * a.numel() <= max_rank_elements:
            scale = row_scale.max()
            divisor = torch.where(scale > 0, scale, torch.ones_like(scale))
            pooled = torch.cat((a / divisor, b / divisor), dim=0)
            singular = torch.linalg.svdvals(pooled - pooled.mean(dim=0))
            total = singular.sum()
            if bool(total > 0):
                p = singular / total
                p = p[p > 0]
                rank = float(torch.exp(-(p * p.log()).sum()))
            else:
                rank = 0.0
        reports[name] = {
            "width": left.shape[1],
            "exact_collisions": int(exact.sum()),
            "near_collisions": int((relative <= relative_tolerance).sum()),
            "mean_relative_distance": float(relative.mean()),
            "relative_distances": relative.cpu().tolist(),
            "effective_rank": rank,
            "rank_status": "computed" if rank is not None else "budget_skipped",
        }
    return {
        "pairs": count,
        "relative_tolerance": relative_tolerance,
        "layers": reports,
        "diagnosis_only": True,
        "release_permitted": False,
    }
