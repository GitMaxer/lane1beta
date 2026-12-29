"""Research V632: input-only relation-context guard for a contextual role locator.

A positive context marker must be present in every independently supplied
positive input, and absent in all negative input contrasts. This is a
conservative lexical/sensory guard, not a semantic parser or response route.
No answers, token IDs, filler identities, lexical rules or reserve labels
enter the fit. Absence of marker only declines experimental relocation.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_contextual_role import _fingerprints,locate_role_crossform,locate_role

@dataclass(frozen=True)
class ContextGuard:
    markers:tuple[str,...]
    positive_count:int
    negative_count:int

def fit_context_guard(positive,negative):
    if not 3<=len(positive)<=512 or not 3<=len(negative)<=512:
        raise ValueError("bounded positive and negative input contrasts required")
    p=[set(_fingerprints(v)) for v in positive]
    n=[set(_fingerprints(v)) for v in negative]
    markers=set.intersection(*p)-set.union(*n)
    return ContextGuard(tuple(sorted(markers)),len(p),len(n))

def guarded_crossform(vectors,model,guard,*,policy="direct"):
    if type(guard) is not ContextGuard or policy not in ("direct","aligned"):raise ValueError("invalid input context guard")
    tokens=set(_fingerprints(vectors));matched=sorted(tokens.intersection(guard.markers))
    if not matched:return None,dict(status="context_declined",marker_matches=0,candidates=[])
    pos,receipt=(locate_role_crossform if policy=="direct" else locate_role)(vectors,model)
    return pos,dict(receipt,marker_matches=len(matched))

def guarded_crossform_phase(vectors,phase,model,guard):
    """Same physical residual as crossform phase, only guarded localization."""
    import numpy as np
    from ziwago.cognition.language.query_preparation import _unit_np
    j,receipt=guarded_crossform(vectors,model,guard)
    if j is None:return None,receipt
    slot=model.reference_slot
    center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
    if not 0<=slot<len(rms) or rms[slot]<=0:raise ValueError("role calibration mismatch")
    residual=np.zeros_like(center);residual[slot]=(_unit_np(np.asarray(vectors)[j])-center[slot])*rms[slot]
    return (residual,j-slot),receipt
