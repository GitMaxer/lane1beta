"""Exact line-step local PA reserve for frozen feature/base-score receipts.
This does not freeze changing organism physiology, nor authorize a fact.
"""
from dataclasses import dataclass
import math
import numpy as np

def slope(old_target, old_rival, target, rival, dot):
    return float(dot)*((target==old_target)-(rival==old_target)-(target==old_rival)+(rival==old_rival))

def apply_bound(current_margin,floor,derivative,tau):
    if not all(math.isfinite(float(x))for x in (current_margin,floor,derivative,tau))or tau<0:
        raise ValueError("nonfinite margin reserve")
    if current_margin<floor-1e-8:raise ValueError("previous reserve already violated")
    if derivative>=0:return tau
    return min(tau,max(0.,(current_margin-floor)/(-derivative)))

def full_dense_bound(scores,old_target,floor,target,rival,dot,tau):
    """Reference: every competitor constraint."""
    out=tau
    for j in range(len(scores)):
        if j==old_target:continue
        out=apply_bound(float(scores[old_target]-scores[j]),floor,slope(old_target,j,target,rival,dot),out)
    return out

def full_sparse_bound(scores,old_target,floor,target,rival,dot,tau):
    """Only two changed columns + max unaffected competitor suffice.
    Scores are old actual frozen-physiology full-vocab scores, not masked output.
    """
    s=np.asarray(scores,dtype=np.float64)
    if s.ndim!=1 or not np.isfinite(s).all()or not all(type(i)is int and 0<=i<len(s)for i in (old_target,target,rival))or target==rival:raise ValueError("invalid score fixture")
    # Changed competitors have distinct derivatives. Unaffected competitors
    # all share one derivative so their largest score is the tightest bound.
    changed={target,rival}-{old_target}
    for j in sorted(changed):
        tau=apply_bound(s[old_target]-s[j],floor,slope(old_target,j,target,rival,dot),tau)
    others=s.copy()
    for j in changed|{old_target}:others[j]=-np.inf
    if np.isfinite(others).any():
        j=int(others.argmax())
        tau=apply_bound(s[old_target]-s[j],floor,slope(old_target,j,target,rival,dot),tau)
    return tau

@dataclass(frozen=True)
class PairReserve:
    phi:tuple
    target:int
    rival:int
    base_margin:float
    floor:float

def pair_margin(A,p):
    return p.base_margin+float(np.asarray(p.phi,dtype=np.float64)@(A[:,p.target].astype(np.float64)-A[:,p.rival].astype(np.float64)))

def bound_pairs(A,reserves,phi,target,rival,tau):
    x=np.asarray(phi,dtype=np.float64)
    for p in reserves:
        m=pair_margin(A,p);d=slope(p.target,p.rival,target,rival,np.asarray(p.phi,dtype=np.float64)@x)
        tau=apply_bound(m,p.floor,d,tau)
    return tau

@dataclass(frozen=True)
class FullReserveView:
    """Immutable cached top-three competitors for a single frozen score view.
    At most two competitors change, so the first unaffected of three is
    provably the largest unaffected competitor. Invalidate on new score view.
    """
    raw:bytes
    target:int
    floor:float
    top3:tuple
    sha:str
    @classmethod
    def issue(cls,scores,target,floor):
        from hashlib import sha256
        s=np.asarray(scores,dtype="<f8")
        if s.ndim!=1 or len(s)<2 or not np.isfinite(s).all()or type(target)is not int or not 0<=target<len(s)or not math.isfinite(floor):raise ValueError("invalid frozen score view")
        w=s.copy();w[target]=-np.inf;top=[]
        for _ in range(min(3,len(s)-1)):
            j=int(w.argmax());top.append(j);w[j]=-np.inf
        if float(s[target]-s[top[0]])<floor-1e-8:raise ValueError("unqualified frozen score margin")
        raw=s.tobytes();sha=sha256(raw+repr((target,float(floor),tuple(top))).encode()).hexdigest()
        return cls(raw,target,float(floor),tuple(top),sha)
    def bound(self,target,rival,dot,tau,*,expected):
        from hashlib import sha256
        if expected!=self.sha or sha256(self.raw+repr((self.target,self.floor,self.top3)).encode()).hexdigest()!=self.sha:raise ValueError("stale frozen score view")
        s=np.frombuffer(self.raw,dtype="<f8")
        if not all(type(i)is int and 0<=i<len(s)for i in (target,rival))or target==rival:raise ValueError("invalid pair")
        changed={target,rival}-{self.target}
        for j in sorted(changed):
            tau=apply_bound(s[self.target]-s[j],self.floor,slope(self.target,j,target,rival,dot),tau)
        for j in self.top3:
            if j not in changed:
                tau=apply_bound(s[self.target]-s[j],self.floor,slope(self.target,j,target,rival,dot),tau);break
        return tau
