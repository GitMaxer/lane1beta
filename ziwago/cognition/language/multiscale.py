"""Prompt-local delayed associations selected by sensory contrast.

Train-only calibration observes pairs of utterances that vary a factor.
The selector receives no response IDs, text, role indices or syntax markers.
Its output is a sensory vector, never a vocabulary score.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .successor_trace import WINDOW, recall_successor, transmit_successor

MAX_LAG = 8
MIN_ENERGY = 0.25


def _validate_basis(basis):
    if (not isinstance(basis, torch.Tensor) or basis.dtype != torch.float64
            or basis.ndim != 2 or basis.shape[1] != 64 or not 1 <= len(basis) <= 8
            or not torch.isfinite(basis).all()
            or not torch.allclose(basis @ basis.T,
                                  torch.eye(len(basis), dtype=basis.dtype, device=basis.device),
                                  atol=1e-8, rtol=1e-8)):
        raise ValueError("A calibrated orthonormal multiscale_basis is required")


@torch.no_grad()
def fit_contrast_basis(core, prompt_pairs):
    """Span of changes in aligned sensory streams, without assigning roles."""
    changes = []
    for left, right in prompt_pairs:
        a, b = core.encode_text(left), core.encode_text(right)
        if not a or len(a) != len(b):
            raise ValueError("Calibration needs non-empty, aligned BPE inputs")
        for i, j in zip(a, b, strict=True):
            if i == j:
                continue
            x = torch.stack((core.get_vec64(i), core.get_vec64(j))).cpu().double()
            if x.shape != (2, 64) or not x.isfinite().all() or (x.norm(dim=1) <= 1e-12).any():
                raise ValueError("Invalid contrast vectors")
            u, v = F.normalize(x, dim=1)
            changes.append(u-v)
    if not changes:
        raise ValueError("Missing contrast variation")
    _, s, axes = torch.linalg.svd(torch.stack(changes), full_matrices=False)
    basis = axes[s > max(1e-8, float(s[0])*1e-6)].contiguous()
    _validate_basis(basis)
    return basis


@torch.no_grad()
def recall_multiscale(vectors, basis, *, rotate=False):
    """Read delays independently, choosing the earliest credible contrast.

    Each lag has its own support and inverse covariance. No padded targets,
    reads across calls or writes involving the terminal cue. If no delay
    resonates, preserve the old one-step decision (including abstention).
    """
    _validate_basis(basis)
    if type(rotate) is not bool:
        raise ValueError("rotate must be boolean")
    axes = basis.roll(1, dims=1) if rotate else basis
    steps, selected, first = [], None, None
    for lag in range(1, min(MAX_LAG, len(vectors)-2)+1):
        direction, details = recall_successor(vectors, lag=lag)
        energy = None
        if direction is not None:
            v = F.normalize(direction.double(), dim=0)
            energy = float((axes.to(v) @ v).square().sum())
            if selected is None and energy >= MIN_ENERGY:
                selected = (lag, direction)
        if lag == 1:
            first = direction
        steps.append(dict(lag=lag, energy=energy, **details))
    if not steps:
        raise ValueError("At least three events are required")
    if selected is None:
        lag, result = (1 if first is not None else None), first
        selection = "fallback"
    else:
        lag, result = selected
        selection = "contrast"
    return result, dict(status="recalled" if result is not None else steps[0]["status"],
                        selection=selection, selected_lag=lag, rotated=rotate,
                        rank=len(axes), scales=steps)


@torch.no_grad()
def multiscale_query(core, prompt_ids, native, *, rotate=False):
    """Run after CA3 routing, before the existing preparatory ticks."""
    ids = core.clause_content_ids(prompt_ids)
    report = dict(content_count=len(ids), truncated=max(0, len(ids)-WINDOW),
                  shift_values=False)
    if len(ids) < 3:
        return native, dict(report, status="short", selected_lag=None, scales=[])
    vectors = torch.stack([core.get_vec64(i) for i in ids[-WINDOW:]])
    recalled, details = recall_multiscale(
        vectors, getattr(core, "multiscale_basis", None), rotate=rotate)
    report.update(details)
    if recalled is None:
        return native, report
    return transmit_successor(core, recalled, native, report)
