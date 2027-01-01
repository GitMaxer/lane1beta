"""A39 FIT-only paired-view local geometric metric.

Within-type variation estimated from actual independent context halves.
No category names, held labels or candidate reader used to fit.
Dense metric is a strong comparator; local metric preserves factor support.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import immutable

def _unit(a):
    x=np.asarray(a,dtype=float);n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(n,1e-12)

@dataclass(frozen=True,init=False,eq=False)
class StableMetric:
    parts:tuple[int,...]
    transforms:tuple
    means:tuple
    ridge:float
    mode:str
    def __init__(self,parts,transforms,means,ridge,mode):
        p=tuple(parts);w=tuple(immutable(z)for z in transforms);m=tuple(immutable(z)for z in means)
        if sum(p)!=64 or len(p)!=len(w)or len(p)!=len(m)or any(q.shape!=(d,d)or t.shape!=(d,)for d,q,t in zip(p,w,m)):
            raise ValueError("fixed 64D metric")
        object.__setattr__(self,"parts",p);object.__setattr__(self,"transforms",w);object.__setattr__(self,"means",m)
        object.__setattr__(self,"ridge",float(ridge));object.__setattr__(self,"mode",mode)

    def apply(self,C):
        a=np.asarray(C,dtype=float)
        if a.ndim!=2 or a.shape[1]!=64 or not np.isfinite(a).all():raise ValueError("finite chart rows")
        out=[];start=0
        for d,W,m in zip(self.parts,self.transforms,self.means):
            x=a[:,start:start+d];present=np.linalg.norm(x,axis=1)>1e-12
            y=_unit((x-m)@W);y[~present]=0
            out.append(y/np.sqrt(len(self.parts)));start+=d
        return np.concatenate(out,axis=1)

def fit_metric(a,b,*,parts=(24,24,16),ridge=.5,mode="relative"):
    x,y=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if x.ndim!=2 or x.shape!=y.shape or x.shape[1]!=64 or len(x)<64 or not np.isfinite(np.r_[x,y]).all()or not np.isfinite(ridge)or ridge<=0 or mode not in ("whiten","relative"):
        raise ValueError("valid paired FIT contexts")
    p=tuple(parts)
    if sum(p)!=64 or any(type(d)is not int or d<=0 for d in p):raise ValueError("64D factor layout")
    ws=[];ms=[];start=0
    for d in p:
        a,b=x[:,start:start+d],y[:,start:start+d];start+=d
        m=(a+b).mean(0)/2;mid=(a+b)/2-m;diff=(a-b)/2
        B=mid.T@mid/len(mid);D=diff.T@diff/len(diff)
        floor=max(float(np.trace(D)/d)*ridge,1e-8)
        l,u=np.linalg.eigh(D+floor*np.eye(d));W=(u*(1/np.sqrt(l)))@u.T
        if mode=="relative":
            l,u=np.linalg.eigh(W@B@W)
            # Strictly positive bounded gain, no dimension deletion.
            scale=np.sqrt(np.clip(l,0,10)/(1+np.clip(l,0,10))+.05)
            W=W@((u*scale)@u.T)
        ws.append(W);ms.append(m)
    return StableMetric(p,ws,ms,ridge,mode)

def retrieval(a,b):
    if len(a)==0:return 0.
    s=_unit(a)@_unit(b).T
    return float(np.mean(s.argmax(1)==np.arange(len(s))))

def select_metric(fit_a,fit_b,cal_a,cal_b,*,parts):
    baseline=retrieval(cal_a,cal_b);options=[(baseline,None)]
    for ridge in (.1,.5,1.):
        for mode in ("whiten","relative"):
            g=fit_metric(fit_a,fit_b,parts=parts,ridge=ridge,mode=mode)
            options.append((retrieval(g.apply(cal_a),g.apply(cal_b)),g))
    score,m=max(options,key=lambda z:z[0])
    return m,baseline,score
