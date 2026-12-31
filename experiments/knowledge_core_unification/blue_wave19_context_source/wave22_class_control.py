"""Matched typed-class control: same gate, historical source pin and cosine.
No answer token is used. Full posterior TV qualification remains a separate arm.
"""
import numpy as np
from ..blue_wave18_ca3_source_gate.gate import classify,check,tv,require
from ..blue_wave18_ca3_source_gate.compatible import Decision
from ..blue_wave17_hypergraph.native_candidate import hasharray

def candidates(witnesses,bank,posterior,pin,*,class_only=False,compatibility=.05):
    p=check(posterior)
    out={}
    for i,w in witnesses.items():
        if i not in bank or w.model_pin!=pin:continue
        v=np.asarray(bank[i],float);require(hasharray(v)==w.pole_sha,'stale physical bank')
        d=tv(p,w.posterior)
        if (int(np.argmax(p))==int(np.argmax(w.posterior))) if class_only else (d<=compatibility):
            out[i]=(d,v)
    return out

def select(witnesses,bank,selected_index,selected_sha,posterior,model_pin,q,*,mode='class_index',threshold=.5,compatibility=.05):
    require(mode=='class_index','class-index ablation only')
    p=check(posterior);state,d=classify(witnesses,selected_index,selected_sha,p,model_pin,threshold=threshold)
    if state!='source_conflict':return Decision(state,None,None,d,None)
    x=np.asarray(q,float);require(x.shape==(64,)and np.isfinite(x).all()and np.linalg.norm(x)>1e-12,'actual query')
    x=x/np.linalg.norm(x)
    rows=sorted(((float(x@(v/np.linalg.norm(v))),i,dist,v)for i,(dist,v)in candidates(witnesses,bank,p,model_pin,class_only=True,compatibility=compatibility).items()),key=lambda z:(-z[0],z[1]))
    if not rows:return Decision('no_qualified_compatible_row',None,None,d,None)
    s,i,dist,v=rows[0]
    if len(rows)>1 and abs(s-rows[1][0])<1e-8 and not np.array_equal(v,rows[1][3]):return Decision('ambiguous_compatible_row',None,None,d,None)
    return Decision('compatible_observed_row',i,tuple(map(float,v)),dist,s)
