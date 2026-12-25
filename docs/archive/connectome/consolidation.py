"""Local DG teaching currents and bounded cortical plasticity.

The fast and slow synapses operate in the same pre-motor space. Only the
ordinary motor projection can turn this space into a vocabulary distribution.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


_MOTOR_WHITEN_CACHE: dict = {}


def _motor_whitening(motor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ridge-whitened pre-motor backprojection for a tied motor matrix.

    Trained tied token embeddings form a narrow cone (mean pairwise cosine
    0.5-0.8), so naive `w_i / ||row_i||^2` credit leaks nearly the same logit
    onto unrelated tokens. Whitening by the vocabulary covariance
    `G = W^T W / N` and dividing by the row leverage `diag(W G^-1 W^T)` makes
    `row_i . c == w_i` for every stored token while suppressing the rest.
    Fixed statistic of the frozen motor matrix: no token identity, position or
    target is inspected. Cached per (data_ptr, version, shape, dtype).
    """
    key = (motor.data_ptr(), int(getattr(motor, "_version", 0)), tuple(motor.shape), motor.dtype)
    entry = _MOTOR_WHITEN_CACHE.get("entry")
    if entry is not None and entry[0] == key:
        return entry[1], entry[2]
    W = motor.detach().float()
    n, d = W.shape
    G = (W.T @ W) / max(1, n)
    ridge = 1e-3 * float(torch.diagonal(G).mean().clamp_min(1e-12))
    A = torch.linalg.inv(G + ridge * torch.eye(d, dtype=G.dtype))
    leverage = ((W @ A) * W).sum(dim=1).clamp_min(1e-6)
    _MOTOR_WHITEN_CACHE["entry"] = (key, A.to(motor.device), leverage.to(motor.device))
    return _MOTOR_WHITEN_CACHE["entry"][1], _MOTOR_WHITEN_CACHE["entry"][2]


def teaching_current(weights: dict[int, float], motor: torch.Tensor) -> torch.Tensor:
    """Backproject sparse signed credit through the whitened motor synapses.

    Replaces correlated cross-talk with the decorrelated pre-motor pattern:
    logits on every stored token land exactly on its credit, foreign tokens
    stay near zero. Same tied projection, only compensated for its anisotropy.
    """
    ids = torch.tensor(list(weights), dtype=torch.long, device=motor.device)
    rows = motor.detach().index_select(0, ids).float()
    credit = rows.new_tensor(list(weights.values()))
    A, leverage = _motor_whitening(motor)
    c = rows.T @ (credit / leverage[ids].float())
    return A @ c


def resonance_gate(score: torch.Tensor, threshold: float, saturation: float) -> torch.Tensor:
    """Same NMDA resonance window for fast recall and a consolidated pattern."""
    if not 0 <= threshold < saturation <= 1:
        raise ValueError("Invalid DG resonance window")
    return ((score - threshold) / (saturation - threshold)).clamp(0, 1).square()


def cortical_current(events: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                     resonance: float, saturation: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Projection norm is the cosine to the learned presynaptic subspace.

    An unfamiliar pattern can still generate through the core. Only the
    learned current is attenuated. No token, position or target is inspected.
    """
    p = F.normalize(events.float(), dim=-1).to(a.dtype) @ a
    gate = resonance_gate(p.float().norm(dim=-1, keepdim=True), resonance, saturation)
    return (p @ b) * gate, gate


@torch.no_grad()
def consolidate_traces(entries: list[dict], motor: torch.Tensor,
                       a: torch.Tensor, b: torch.Tensor, *, gain: float, resonance: float) -> dict:
    """SWS orthogonal delta rule. No strings, vocabulary search, or reverse graph.

    A acquires orthogonal directions of replayed cortical activity. B learns
    the residual teaching current. Once A fills up, count unseen directions
    instead of silently recycling them and overwriting earlier associations.
    """
    if not 0 <= gain <= 1:
        raise ValueError("SWS replay gain must be in [0,1]")
    basis, syn = a.detach().float().clone(), b.detach().float().clone()
    rank = int(basis.any(dim=0).sum())
    start = rank
    skipped = {"unsupported": 0, "rank_full": 0, "zero_gain": 0, "already_encoded": 0}
    writes = 0
    smallest_novelty = 1.0
    eps = torch.finfo(basis.dtype).eps ** 0.5
    for entry in entries:
        trace = entry.get("cortical_trace")
        if trace is None or not entry["weights"] or not entry.get("tagged", False):
            skipped["unsupported"] += 1
            continue
        if not gain:
            skipped["zero_gain"] += 1
            continue
        x = F.normalize(trace.to(basis), dim=0)
        if not x.any():
            skipped["unsupported"] += 1
            continue
        # Reorthogonalization protects small innovations in similar contexts.
        innovation = x - basis @ (x @ basis)
        innovation -= basis @ (innovation @ basis)
        norm = innovation.norm()
        novel = bool(norm > eps)
        if novel:
            if rank >= basis.size(1):
                skipped["rank_full"] += 1
                continue
            basis[:, rank].copy_(innovation / norm)
            rank += 1
        p = x @ basis
        goal = teaching_current(entry["weights"], motor)
        err = goal - p @ syn
        if err.norm() <= eps * goal.norm():
            skipped["already_encoded"] += 1
            continue
        if novel:
            # Only the new axis changes. Older traces are orthogonal to it,
            # so their motor currents and subspace gate stay unchanged.
            # Bound amplification of nearly redundant events by the angular
            # resolution of the fast synapse, rather than a fitted scalar.
            syn[rank - 1].add_(err / norm.clamp_min((1 - resonance ** 2) ** .5), alpha=gain)
            smallest_novelty = min(smallest_novelty, float(norm))
        else:
            # Replayed/corrected trace already spans existing synapses.
            syn.addr_(p, err, alpha=gain)
        writes += 1
    if not torch.isfinite(basis).all() or not torch.isfinite(syn).all():
        raise FloatingPointError("Nonfinite SWR teaching signal")
    report = dict(sws_transferred_tokens=writes, sws_rank_before=start, sws_rank_after=rank,
                  sws_delta_a=float((basis - a).norm()), sws_delta_b=float((syn - b).norm()),
                  sws_min_innovation=smallest_novelty if rank > start else None,
                  sws_trace_skips=skipped)
    a.copy_(basis)
    b.copy_(syn)
    return report
