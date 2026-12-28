"""One learned sensory variable site; exact unique filler relocation.

Training uses only input token-vector sequences. The resolver knows the
observed variable-site vectors, never associated answers or output tokens.
Missing/ambiguous identity declines transport; caller uses stock phase.
This is an observed-input identity control, NOT a generalized role parser.
"""
import numpy as np
from ziwago.cognition.language.query_preparation import _unit_np

def fit_role_vectors(training_vectors,phase):
    x=np.asarray(training_vectors)
    rms=phase["rms"].detach().cpu().numpy()
    active=np.flatnonzero(rms>0)
    if x.ndim!=3 or x.shape[1:]!=(len(rms),64) or len(x)<2 or len(active)!=1 or not np.isfinite(x).all():
        raise ValueError("one independently varied sensory role required")
    slot=int(active[0]);keys=x[:,slot,:].copy()
    if len(set(r.tobytes() for r in keys))!=len(keys):raise ValueError("unique train filler vectors required")
    return slot,keys

def resolve_role_phase(token_vectors,phase,slot,keys):
    x=np.asarray(token_vectors)
    if x.ndim!=2 or x.shape[1]!=64 or not np.isfinite(x).all():raise ValueError("invalid input vectors")
    matches=[i for i,row in enumerate(x) if any(np.array_equal(row,k) for k in keys)]
    if len(matches)!=1:return None,dict(status="missing" if not matches else "ambiguous",match_count=len(matches))
    i=matches[0]
    center=phase["center"].detach().cpu().numpy();rms=phase["rms"].detach().cpu().numpy()
    residual=np.zeros_like(center);residual[slot]=(_unit_np(x[i])-center[slot])*rms[slot]
    return (residual,i-slot),dict(status="unique",match_count=1,observed_position=i,reference_position=slot)
