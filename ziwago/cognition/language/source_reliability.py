"""Wave42: explicit, bounded pre-Mesh cue gains. No persistent gate or logits."""
from __future__ import annotations

import math

SOURCE_ROUTES = ("readout", "episodic", "tdr", "ca3")
GAIN_MIN, GAIN_MAX = 0.75, 1.25


def validate_source_gains(gains):
    """Require a complete, finite, positive profile; return an owned copy."""
    if (type(gains) is not dict or set(gains) != set(SOURCE_ROUTES)
            or any(type(v) not in (int, float) or not math.isfinite(v)
                   or not GAIN_MIN <= v <= GAIN_MAX for v in gains.values())):
        raise ValueError("Source gains require every context route within [0.75, 1.25]")
    return {r: float(gains[r]) for r in SOURCE_ROUTES}


def mix_weighted_source_cues(q_vec, base_inputs, readout, episodic, tdr, apical, gains):
    """Apply gains AFTER the native per-source normalization.

    Query/prefix stay at unit strength. CA3 retains its existing resonance
    amplitude. Zero/absent cues remain absent. No learned vocabulary, score
    fusion, candidate address or target token is inspected here.
    """
    import torch
    import torch.nn.functional as F

    gains = validate_source_gains(gains)
    base = [F.normalize(v.to(q_vec), p=2, dim=0) for v in base_inputs]
    actual_norms = {}
    for route, v in zip(SOURCE_ROUTES[:3], (readout, episodic, tdr)):
        if float(v.norm()) > 0.0:
            cue = F.normalize(v.to(q_vec), p=2, dim=0)
            if gains[route] != 1.0:
                cue = cue * gains[route]
            base.append(cue)
            actual_norms[route] = float(cue.norm())
        else:
            actual_norms[route] = 0.0
    ca3 = apical.to(q_vec)
    if gains["ca3"] != 1.0:
        ca3 = ca3 * gains["ca3"]
    actual_norms["ca3"] = float(ca3.norm())
    state = F.normalize(torch.stack(base, dim=0).sum(dim=0) + ca3, p=2, dim=0)
    active = [r for r in SOURCE_ROUTES if actual_norms[r] > 0.]
    effective = [r for r in active if gains[r] != 1.]
    return state, {
        "schema": "ziwago.mesh_source_reliability.v1",
        "status": "experimental_bounded_cue_gain",
        "source_gains": gains,
        "cue_norms_after_gain": actual_norms,
        "active_sources": active,
        "effective_nonunit_sources": effective,
        "gate_applied": bool(effective),
        "decoder_logit_path": False,
    }
