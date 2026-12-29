"""Research V646: physically carry an epistemic source/role cue, no output rule.

Only an explicitly localized unobserved/conflicting input role or a
positively detected ambiguity emits the shared cue. Unsupported single
forms and unsupported intent remain stock. Known source membership is not
proof of decoder knowledge. The perturbation is in an unused sensory phase
site; original role payload is preserved, then native binding/transmission
and projection decide actual generated tokens.
"""
from __future__ import annotations
import numpy as np
from .native_contextual_role import _fingerprints
from .native_role_context_guard import guarded_crossform
from .native_scope_signed_intent import locate_signed_scope

def evidence_status(vectors,*,role,guard,boundaries,intent,inventory,coordination=None):
    t=_fingerprints(vectors)
    multi=any(x in boundaries for x in t[:-1])
    coord=None
    if multi:j,r=locate_signed_scope(vectors,role,guard,boundaries,intent)
    else:
        j,r=guarded_crossform(vectors,role,guard)
        if coordination is not None:
            from .native_role_coordination import locate_coordination
            coord=locate_coordination(vectors,coordination,guard)
            if coord["status"]=="ambiguous":
                j=None;r=dict(status="ambiguous",prior_role=r,coordination=coord)
    support=inventory.observe_role(vectors,j,local_status=r["status"])
    # Do not silently rewrite all grammar misses as unknown facts.
    admitted=support["status"] in ("unobserved","conflicting") or (j is None and r["status"]=="ambiguous")
    return dict(admitted=admitted,support=support,role=r,position=j,multiclause=multi,coordination=coord)

def evidence_cue(phase,reference_slot,*,seed=646001):
    rms=phase["rms"].detach().cpu().numpy()
    if type(reference_slot) is not int or not 0<=reference_slot<len(rms) or rms[reference_slot]<=0:
        raise ValueError("invalid active role site")
    vacant=np.flatnonzero(rms==0)
    if not len(vacant):raise ValueError("no inactive phase site for cue")
    site=int(vacant[0])
    rng=np.random.default_rng(seed);v=rng.normal(size=64);v=v/np.linalg.norm(v)*float(rms[reference_slot])
    return site,v

def inject_evidence(residual,shift,phase,reference_slot,*,admitted,seed=646001):
    a=np.asarray(residual)
    if a.shape!=tuple(phase["center"].shape) or not np.isfinite(a).all() or type(admitted) is not bool:
        raise ValueError("invalid physical residual")
    if not admitted:return residual,shift
    site,v=evidence_cue(phase,reference_slot,seed=seed)
    if np.any(a[site]):
        raise ValueError("refuse overwrite of active sensory site")
    b=a.copy();b[site]=v
    return b,shift
