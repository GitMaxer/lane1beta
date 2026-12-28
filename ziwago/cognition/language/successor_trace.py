"""Prompt-local transition memory for Flat's one-pole sensory path.

Only the native content stream enters this operator. The terminal vector
probes a matrix built *before* it arrived. No persistent bank or readout.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

WINDOW = 64
RIDGE = 0.01
MIN_FAMILIARITY = 0.90
MIN_COHERENCE = 0.85
CONTEXT_GAIN = 0.12


@torch.no_grad()
def recall_successor(vectors: torch.Tensor, *, shift_values: bool = False, lag: int = 1):
    """Recursive ridge prediction over a delayed content-event pair.

    P is the regularized inverse key covariance. M maps a presynaptic
    direction to the following vector. A cyclic shift of *values alone*
    is an experimental intervention, holding keys, cue and P fixed.
    """
    if (not isinstance(vectors, torch.Tensor) or not vectors.is_floating_point()
            or vectors.ndim != 2 or vectors.shape[1] != 64
            or not 3 <= len(vectors) <= WINDOW or not vectors.isfinite().all()):
        raise ValueError("Expected 3..64 finite 64D floating-point vectors")
    if type(lag) is not int or not 1 <= lag <= len(vectors)-2:
        raise ValueError("Lag must leave a completed write before the cue")
    x = vectors.double()
    norms = x.norm(dim=1, keepdim=True)
    if not norms.isfinite().all() or (norms <= 1e-12).any():
        raise ValueError("Invalid sensory vector norm")
    x = x / norms
    keys, values, cue = x[:-(lag+1)], x[lag:-1], x[-1]
    if shift_values:
        values = values.roll(-1, 0)

    precision = torch.eye(64, dtype=x.dtype, device=x.device) / RIDGE
    memory = torch.zeros_like(precision)
    for key, value in zip(keys, values, strict=True):
        projected = precision @ key
        gain = projected / (1 + key @ projected)
        memory.add_(torch.outer(value - memory @ key, gain))
        precision.sub_(torch.outer(gain, projected))

    prediction = memory @ cue
    familiarity = float(1 - RIDGE * (cue @ precision @ cue))
    coherence = float(prediction.norm())
    status = ("unfamiliar" if familiarity < MIN_FAMILIARITY else
              "weak_read" if coherence < MIN_COHERENCE else "recalled")
    report = dict(writes=len(keys), familiarity=familiarity, coherence=coherence, status=status)
    if status != "recalled":
        return None, report
    return F.normalize(prediction, dim=0).to(vectors), report


@torch.no_grad()
def successor_query(core, prompt_ids, native, *, shift_values=False):
    """Pass the recovered direction through the existing temporal codec once."""
    ids = core.clause_content_ids(prompt_ids)
    report = dict(content_count=len(ids), truncated=max(0, len(ids)-WINDOW),
                  shift_values=shift_values)
    if len(ids) < 3:
        return native, dict(report, status="short", writes=0)
    vectors = torch.stack([core.get_vec64(i) for i in ids[-WINDOW:]])
    recalled, details = recall_successor(vectors, shift_values=shift_values)
    report.update(details)
    if recalled is None:
        return native, report
    return transmit_successor(core, recalled, native, report)


def transmit_successor(core, recalled, native, report):
    """One temporal transmission after selection, never one per attempted lag."""
    transmitted = core._transmit_temporal_vector(recalled.to(native))
    if not transmitted.isfinite().all() or transmitted.shape != native.shape:
        raise ValueError("Invalid successor transmission")
    if transmitted.norm() <= 1e-6:
        return native, dict(report, status="silent_transmission")
    chosen = F.normalize(transmitted + CONTEXT_GAIN * native, dim=0)
    report["cosine_to_native"] = float(F.cosine_similarity(chosen, native, dim=0))
    return chosen, report
