"""Fresh actual relational worlds with source-qualified conditional drift."""
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import paired
from ..purple_hkb_deep_law_jan01.histories import World,FEATURES,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write

def affected(cell,regime):
    if regime=="slice":return cell[1]==1
    if regime=="conditional":return cell[0] in (0,1) and cell[5]==1
    if regime=="random":return cell[1]==2
    raise ValueError(regime)
def world(seed,regime):
    w=World(seed)
    # Independent rule feature has actual receipt coverage only outside
    # drift domain, proving feature-specific root compatibility rather
    # than claiming old Pin current after shared receipt revision.
    def filtered(s):
        if not affected(s.cell,regime):return s
        return replace(s,states=tuple({f:p for f,p in state.items()if f!=17}for state in s.states))
    w.fit=list(map(filtered,w.fit));w.cal=list(map(filtered,w.cal));w.held=list(map(filtered,w.held))
    w.initial();w.extend();return w
def changed_alpha(w,cell,regime):
    assert affected(cell,regime)
    if regime=="random":
        bits=int.from_bytes(sha256(str((w.seed,cell,"drift")).encode()).digest()[:8],"big")
        return .10+.80*(bits/(2**64-1))
    angle=1.35 if regime=="slice" else .85+.22*cell[1]
    R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    z=np.array([1.,0.])
    for i,j in enumerate(cell):
        m=w.oracle_matrices[i][j]
        if i==1:m=R@m
        z=z@m
    return .5+.4*z[0]
def after_state(w,s,regime):
    p=np.asarray(s.states[2][8]);a=changed_alpha(w,s.cell,regime)
    q=dict(s.states[3]);q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    return q
def revisions(w,samples,regime,revision,prior,*,restore=False,held=False):
    out=[]
    for s in samples:
        if not affected(s.cell,regime):continue
        state=s.states[3]if restore else after_state(w,s,regime)
        prefix="held-truth"if held else("fit"if s.partition=="fit"else"cal")
        for group in ("red","blue"):
            out.append(Write(paired(s.tag+"-event-2",prefix+"-"+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],state,
                                    place=("lab",s.context,s.time),revision=revision),prior))
    return out
