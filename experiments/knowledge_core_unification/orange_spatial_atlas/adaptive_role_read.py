"""A22: empirical selective width policy; no source/native authority."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Gate:
    score:float
    margin:float
    cal_issued:int
    cal_correct:int
    cal_unknown:int

def choose_gate(score,margin,correct,known):
    s,m=np.asarray(score,dtype=float),np.asarray(margin,dtype=float)
    c,k=np.asarray(correct),np.asarray(known)
    if s.ndim!=1 or m.shape!=s.shape or c.shape!=s.shape or k.shape!=s.shape or c.dtype!=np.bool_ or k.dtype!=np.bool_ or not np.isfinite(np.r_[s,m]).all()or np.any(m<0)or np.any(c&~k):
        raise ValueError("calibration records")
    if k.sum()<8 or (~k).sum()<8:return None
    opts=[]
    for a in (.15,.2,.3,.4,.5,.6,.7,.8,.9):
        for b in (.005,.01,.02,.03,.05,.08,.12):
            q=(s>=a)&(m>=b);issued=int((q&k).sum());hit=int((q&c).sum());unknown=int((q&~k).sum())
            if issued>=8 and hit/issued>=.95 and unknown==0:opts.append(Gate(a,b,issued,hit,unknown))
    return max(opts,key=lambda g:(g.cal_issued,g.cal_correct,g.score,g.margin))if opts else None

def admit(g,s,m):
    return False if g is None else bool(s>=g.score and m>=g.margin)
