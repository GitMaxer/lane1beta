"""Audit previously invariant sensory sites using verified input sequences only."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .query_preparation import validate_phase_map
from .role_alignment import align_span_vectors, transport_event


@torch.no_grad()
def reopen_sites(core, phase, prompts):
    """Propose a new calibration without mutating the live reference.

    Uses canonicalized input forms of the reference width. Refuse to treat
    padding as evidence. Width mismatches are counted, not truncated.
    Existing active-site center and gain are preserved exactly. This does
    change the distribution of the normalized signal and requires revalidation.
    """
    next_phase = validate_phase_map(phase)
    maps = next_phase.get("span_maps", ())
    rows = []
    skipped = 0
    for prompt in prompts:
        ids = core.encode_text(prompt)
        if not ids:
            raise ValueError("An empty prompt provides no sensory evidence")
        tokens = transport_event(ids, maps, alignment=next_phase.get("alignment"))
        v = torch.stack([core.get_vec64(int(token)) for token in tokens])
        if "span_widths" in next_phase:
            v = align_span_vectors(tokens,v,maps,next_phase["span_widths"])
        if v.ndim!=2 or v.shape[1]!=64 or not torch.isfinite(v).all() or (v.norm(dim=1)==0).any():
            raise ValueError("Invalid aligned observation")
        if len(v)!=len(next_phase["rms"]):
            skipped += 1
            continue
        rows.append(F.normalize(v.detach().cpu().double(),dim=1))
    if len(rows)<2:
        raise ValueError("Need at least two aligned input sequences")
    x = torch.stack(rows)
    changed = (next_phase["rms"] == 0) & (x != x[0]).any(-1).any(0)
    mean = x.mean(0)
    scale = (x - mean).square().sum(-1).mean(0).sqrt()
    next_phase["center"][changed] = mean[changed]
    next_phase["rms"][changed] = scale[changed]
    return validate_phase_map(next_phase), dict(aligned=len(rows),unmatched_width=skipped,
                                              sites=changed.nonzero().flatten().tolist())
