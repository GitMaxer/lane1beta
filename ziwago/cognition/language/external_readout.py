"""Offline, fixed-representation training of the native SLL projector.

This is deliberately *not* the sequential local learning rule: all positions
in one minibatch use the same W, and the loss is mean cross entropy.  Only the
returned candidate matrix is trained.  No live state, cortex, Mesh, token map,
or online optimiser is changed.  Import needs a separate compatibility gate;
this module is not a loader, and has no path to produce an organism checkpoint.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

LEARNING_RULE_ID = "readout_mean_cross_entropy_v1"
LIVE_REFINEMENT_MODE = "chemistry_gain_only"


@dataclass(frozen=True)
class ExternalReadoutResult:
    weights: torch.Tensor
    report: dict[str, Any]


def _positive_int(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_scalar(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'} and finite")
    return value


@torch.no_grad()
def fit_external_readout(loop, features: torch.Tensor, targets: torch.Tensor,
                         event_mask: torch.Tensor, *, epochs: int = 1,
                         batch_size: int = 32, learning_rate: float = 0.1,
                         anchor_strength: float = 0.0,
                         norm_corridor: tuple[float, float] | None = None,
                         max_logits_bytes: int = 32 << 20) -> ExternalReadoutResult:
    """Return a candidate W for genuine *captured* SLL observations.

    ``features`` is [N, d_features] or [B, L, d_features], ``targets`` contains
    *token IDs* (not columns), and ``event_mask`` must explicitly mark valid
    evidence on the same position axes. The caller owns feature provenance
    validation and must only pass training examples. Coordinates and vocabulary
    are fixed; no implicit new-token registration, label smoothing, teacher or
    feature map is introduced. Device is that of the existing W. Computation
    takes place in float32; candidate is rounded to the source W dtype.

    Objective per minibatch: CE(XW, y) + anchor_strength/2 * ||W - W_base||².
    An optional positive column-norm corridor projects each step onto the
    corridor; it does not claim that firing rates or warmup are calibrated.
    """
    epochs = _positive_int(epochs, "epochs")
    batch_size = _positive_int(batch_size, "batch_size")
    max_logits_bytes = _positive_int(max_logits_bytes, "max_logits_bytes")
    lr = _finite_scalar(learning_rate, "learning_rate")
    anchor = _finite_scalar(anchor_strength, "anchor_strength", allow_zero=True)
    if norm_corridor is not None:
        if not isinstance(norm_corridor, (tuple, list)) or len(norm_corridor) != 2:
            raise ValueError("norm_corridor must be a (minimum, maximum) pair")
        low, high = (_finite_scalar(v, "norm corridor bound") for v in norm_corridor)
        if high < low:
            raise ValueError("norm corridor is reversed")
        norm_corridor = (low, high)

    source = loop.w_projector
    ids = list(loop.token_ids)
    if (not torch.is_tensor(source) or source.ndim != 2 or not source.is_floating_point()
            or source.shape != (loop.d_features, len(ids)) or len(ids) < 2
            or any(not isinstance(t, int) or isinstance(t, bool) or t < 0 for t in ids)
            or len(set(ids)) != len(ids)
            or dict(loop.token_to_col) != {token: i for i, token in enumerate(ids)}
            or not torch.isfinite(source).all()):
        raise ValueError("Invalid fixed SLL projector or vocabulary")
    if (not torch.is_tensor(features) or not features.is_floating_point()
            or features.ndim not in (2, 3) or features.shape[-1] != loop.d_features
            or not torch.is_tensor(targets) or targets.dtype != torch.long
            or not torch.is_tensor(event_mask) or event_mask.dtype != torch.bool
            or targets.shape != features.shape[:-1] or event_mask.shape != targets.shape):
        raise ValueError("Expected floating SLL features and paired Long targets / Bool event_mask")
    num = targets.numel()
    if num == 0:
        raise ValueError("No positions")
    mask = event_mask.reshape(-1)
    active = int(mask.sum().item())
    if active == 0:
        raise ValueError("No positions with genuine event evidence")
    labels = targets.reshape(-1)[mask.to(targets.device)].tolist()
    if any(t not in loop.token_to_col for t in labels):
        raise ValueError("Training ID outside fixed SLL vocabulary")
    selected = features.reshape(-1, int(loop.d_features))[mask.to(features.device)]
    if not bool(torch.isfinite(selected).all()):
        raise ValueError("Non-finite event-bearing feature")
    if not bool((selected.abs().amax(dim=1) > 0).all()):
        raise ValueError("Event-bearing row has zero evidence")
    # Use the actual decoder transform, including a calibrated axis when present.
    # No other score path or representation is fitted.
    with torch.autocast(device_type=source.device.type, enabled=False):
        rows = loop.decoder_input(selected.to(device=source.device, dtype=torch.float32))
    if (rows.shape != selected.shape or not torch.isfinite(rows).all()
            or not bool((rows.abs().amax(dim=1) > 0).all())):
        raise ValueError("Decoder removed all evidence or produced an invalid feature")
    columns = torch.tensor([loop.token_to_col[t] for t in labels], dtype=torch.long,
                           device=source.device)
    # logits/softmax share storage via in-place exp after stable logsumexp.
    # Allow a conservative 2-logit-workspace reserve; this is not a whole-process
    # RAM limit (candidate, gradient, rows, reductions etc. are separate).
    bytes_per_row = 2 * len(ids) * rows.element_size()
    if max_logits_bytes < bytes_per_row:
        raise ValueError("Logit workspace limit cannot hold even one position")
    effective_batch = min(batch_size, active, max_logits_bytes // bytes_per_row)
    base = source.detach().to(dtype=torch.float32)
    weights = base.clone()
    losses = []
    for _ in range(epochs):
        accumulated = 0.0
        for start in range(0, active, effective_batch):
            x = rows[start:start + effective_batch]
            y = columns[start:start + effective_batch]
            with torch.autocast(device_type=source.device.type, enabled=False):
                logits = x @ weights
                ridx = torch.arange(len(x), device=source.device)
                # Keep the common offset removed throughout CE and gradient.
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Non-finite external readout logits")
                logits.sub_(logits.max(dim=-1).values[:, None])
                logz = logits.logsumexp(dim=-1)
                nll = logz - logits[ridx, y]
                if not bool(torch.isfinite(nll).all()):
                    raise ValueError("Unrepresentable external readout NLL")
                accumulated += float(nll.double().sum().item())
                logits.sub_(logz[:, None]).exp_()
                logits[ridx, y] -= 1.0
                gradient = x.T @ logits
            gradient.div_(len(x))
            if anchor:
                gradient.add_(weights - base, alpha=anchor)
            weights.add_(gradient, alpha=-lr)
            if norm_corridor is not None:
                norms = weights.norm(dim=0)
                if bool((norms == 0).any()):
                    raise ValueError("Cannot project a zero column into a positive norm corridor")
                weights.mul_(norms.clamp(*norm_corridor) / norms)
            if not torch.isfinite(weights).all():
                raise ValueError("External readout produced non-finite weights")
        losses.append(accumulated / active)
    candidate = weights.to(dtype=source.dtype)
    if not torch.isfinite(candidate).all():
        raise ValueError("External readout overflows receiver dtype")
    norms = candidate.float().norm(dim=0)
    if norm_corridor is not None:
        # Representable precision is receiver-dependent. Reject rather than
        # claiming a corridor achieved before downcasting applies after import.
        eps = 8 * torch.finfo(candidate.dtype).eps * norm_corridor[1]
        if bool(((norms < norm_corridor[0] - eps) | (norms > norm_corridor[1] + eps)).any()):
            raise ValueError("Receiver dtype cannot represent the requested norm corridor")
    report = {
        "learning_rule_id": LEARNING_RULE_ID,
        "live_refinement_mode": LIVE_REFINEMENT_MODE,
        "scope": "native SLL projector candidate, frozen captured features; no live import",
        "dtype": str(candidate.dtype), "device": str(candidate.device),
        "positions": num, "event_positions": active, "masked_positions": num - active,
        "epochs": epochs, "requested_batch_size": batch_size,
        "effective_batch_size": effective_batch, "learning_rate": lr,
        "anchor_strength": anchor, "epoch_nll_at_step_weights": losses,
        "norm_corridor_requested": list(norm_corridor) if norm_corridor is not None else None,
        "norm_min": float(norms.min()), "norm_max": float(norms.max()),
        "projector_delta_l2": float((candidate.float() - base).norm()),
        "sequential_learning_parity_claimed": False,
    }
    return ExternalReadoutResult(candidate, report)
