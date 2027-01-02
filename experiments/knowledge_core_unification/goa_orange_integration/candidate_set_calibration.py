"""Finite explicit numeric candidate sets; no target or source authority."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode

@dataclass(frozen=True)
class RankedObservation:
    group:str
    candidates:tuple
    distances:tuple
    observed:str

@dataclass(frozen=True)
class CandidateSetCalibration:
    mode:str
    risk:tuple
    groups:tuple
    order_rank:int
    threshold:float|None
    identity_sha:str
    exchangeability_verified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class CandidateSet:
    candidates:tuple
    status:str
    calibration_sha:str
    execution_permitted:bool=field(default=False,init=False)

def _risk(alpha):
    if type(alpha)is not tuple or len(alpha)!=2 or any(type(a)is not int for a in alpha)or not 0<alpha[0]<alpha[1]<=10000:raise ValueError('bounded rational risk')
    return alpha

def _name(x):
    return type(x)is str and 0<len(x)<=256

def _array(candidates,distances):
    if type(candidates)is not tuple or not 1<=len(candidates)<=256 or any(not _name(x)for x in candidates)or len(set(candidates))!=len(candidates):
        raise ValueError('unique explicit candidate inventory')
    if type(distances)is not tuple or len(distances)!=len(candidates):raise ValueError('one exact distance per candidate')
    x=np.asarray(distances,dtype=np.float64)
    if x.shape!=(len(candidates),)or not np.isfinite(x).all()or (abs(x)>1e12).any():raise ValueError('finite bounded scores')
    return x

def _gap(x,mode):
    d=x-x.min()
    if mode=='normalized_gap':
        scale=max(float(np.mean(d)),1e-12);d=d/scale
    return d

def fit_candidate_set(rows,*,mode='rank',risk=(1,10)):
    if mode not in ('rank','gap','normalized_gap')or type(rows)is not tuple or not 1<=len(rows)<=4096:raise ValueError('bounded group inventory and score policy')
    num,den=_risk(risk);groups={};receipts=[]
    for r in rows:
        if type(r)is not RankedObservation or not _name(r.group)or r.observed not in r.candidates:raise ValueError('explicit observed calibration match')
        x=_array(r.candidates,r.distances);i=r.candidates.index(r.observed)
        score=float((x<=x[i]).sum())if mode=='rank'else float(_gap(x,mode)[i])
        groups[r.group]=max(groups.get(r.group,0.),score)
        receipts.append((r.group,r.candidates,tuple(map(float,x)),r.observed))
    gs=tuple(sorted(groups.items()));m=len(gs);rank=((m+1)*(den-num)+den-1)//den
    threshold=None if rank>m else sorted(v for g,v in gs)[rank-1]
    ident=sha256(encode(dict(version='goa.explicit-candidate-set-cal.v1',mode=mode,risk=risk,groups=gs,rank=rank,threshold=threshold,observations=tuple(receipts)))).hexdigest()
    return CandidateSetCalibration(mode,risk,gs,rank,threshold,ident)

def apply_candidate_set(calibration,*,candidates,distances):
    if type(calibration)is not CandidateSetCalibration or calibration.mode not in ('rank','gap','normalized_gap'):raise ValueError('typed detached calibration')
    x=_array(candidates,distances)
    if calibration.threshold is None:return CandidateSet(candidates,'insufficient_groups_full_set',calibration.identity_sha)
    t=calibration.threshold
    if not np.isfinite(t)or t<0:raise ValueError('finite nonnegative threshold')
    if calibration.mode=='rank':
        if int(t)!=t or t<1:raise ValueError('integer worst rank')
        bound=np.sort(x)[min(len(x),int(t))-1];keep=x<=bound
    else:keep=_gap(x,calibration.mode)<=t
    return CandidateSet(tuple(v for v,k in zip(candidates,keep,strict=True)if k),'candidate_set_only',calibration.identity_sha)
