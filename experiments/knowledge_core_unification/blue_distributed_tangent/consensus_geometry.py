"""Recover a typed cross-facet subspace from sparse-corrupted paired evidence.

Instead of generic RPCA on coherent semantic fields, discover local convex
orientation laws and ordinal equalities by FIT consensus, independently
qualify each on CAL, then intersect their linear tangent constraints.
The resulting nullspace is used only if the whole chart reconstructs ≥90%
of FIT and CAL with exact sparse residual coding. No held target identity.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from .manifold import Chart,evidence_panels,_issue_chart
from .memory import free
from .coupled import _P,_R

TOL=1e-9
@dataclass(frozen=True)
class Result:
    chart:Chart|None
    rules:tuple
    rank:int|None
    fit_exact:int
    cal_exact:int
    fit_total:int
    cal_total:int

def _tensor(fields):
    return np.asarray([[p for i,l,p in f.rows] for f in fields]),np.asarray([[l for i,l,p in f.rows] for f in fields])

def _candidate(x,y,target):
    # Candidate transforms from distinct observed source facets; no same target.
    src=[j for j in range(x.shape[1]) if j!=target]
    vectors=np.einsum("pij,naj->napi",_P,x[:,src]).reshape(len(x),len(src)*6,3)
    v=vectors.transpose(1,0,2);best=None;score=-1
    for i in range(len(v)):
        support=int(np.sum(np.max(abs(v[i]-y),axis=1)<TOL))
        if support>score:
            best=((src[i//6],i%6,1.),);score=support
    single=(best,score);best=None;score=-1
    # Robust median of per-observation segment coefficients. When a majority
    # of the three observed facets is intact, true alpha is repeated. Median
    # is FIT-only; CAL independently validates the selected law.
    for i in range(len(v)):
        for j in range(i+1,len(v)):
            if i//6==j//6:continue
            d=v[i]-v[j];den=np.square(d).sum(1);keep=den>1e-12
            if not keep.any():continue
            alpha=float(np.clip(np.median(np.sum((y[keep]-v[j,keep])*d[keep],axis=1)/den[keep]),0,1))
            if alpha<=1e-8 or alpha>=1-1e-8:continue
            predicted=alpha*v[i]+(1-alpha)*v[j]
            support=int(np.sum(np.max(abs(predicted-y),axis=1)<TOL))
            if support>score:
                best=((src[i//6],i%6,alpha),(src[j//6],j%6,1-alpha));score=support
    return single,(best,score)

def _predict(x,terms):
    out=np.zeros((len(x),3))
    for src,p,w in terms:out+=w*np.einsum("ij,nj->ni",_P[p],x[:,src])
    return out

def fit_consensus(calibration,location,predicate,*,max_outliers=1,pair_mode="coexist"):
    require(type(max_outliers)is int and 1<=max_outliers<=2 and pair_mode in ("coexist","compete"),"bounded residual limit")
    location,epoch,fit,cal,groups,pins=evidence_panels(calibration,location,predicate)
    x,l=_tensor(fit);y,m=_tensor(cal);n=x.shape[1];dim=3*n;rules=[];constraints=[]
    # Predeclared strict exact relation support threshold: FIT ≥50%, CAL ≥45%.
    # The null/held result never adjusts these limits.
    for target in range(n):
        # Single-source and two-source equations are not competing labels.
        # Both can be genuine and independently informative constraints.
        candidates=_candidate(x,x[:,target],target)
        if pair_mode=="compete":candidates=(max(candidates,key=lambda r:r[1]),)
        for terms,fs in candidates:
            if terms is None:continue
            cs=int(np.sum(np.max(abs(_predict(y,terms)-y[:,target]),axis=1)<TOL))
            if fs>=.5*len(x) and cs>=.45*len(y):
                c=np.zeros((2,dim));c[:,3*target:3*target+2]=np.eye(2)
                for src,p,w in terms:c[:,3*src:3*src+2]-=w*_R[p]
                constraints.extend(c);rules.append(dict(kind="orientation",target=target,terms=terms,fit=fs,cal=cs))
        candidates=[(int(np.sum(l[:,j]==l[:,target])),j) for j in range(n) if j!=target]
        fs,j=max(candidates)
        cs=int(np.sum(m[:,j]==m[:,target]))
        if fs>=.5*len(x) and cs>=.45*len(y):
            c=np.zeros(dim);c[3*target+2]=1;c[3*j+2]=-1
            constraints.append(c);rules.append(dict(kind="level",target=target,source=j,fit=fs,cal=cs))
    if not constraints:return Result(None,tuple(rules),None,0,0,len(fit),len(cal))
    _,sv,v=np.linalg.svd(np.asarray(constraints),full_matrices=True)
    rank=dim-int(np.count_nonzero(sv>1e-8))
    if not 0<rank<dim:return Result(None,tuple(rules),rank,0,0,len(fit),len(cal))
    a=v[-rank:].T;mean=np.zeros(dim)
    route=location+(predicate,*calibration.roles[predicate]);binding=(calibration._owner,calibration._atlas,epoch)
    proof=sha256(encode([calibration._owner.namespace,pins,"consensus-v1",pair_mode,rules])).hexdigest()
    p=Chart(calibration,epoch,route,fit[0].mask,rank,mean.astype("<f8").tobytes(),a.astype("<f8").tobytes(),
            True,0.,0.,groups,proof,"",binding)
    chart=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,True,0.,0.,groups,proof,p.computed(),binding)
    # Strict source reconstruction test of the whole jointly learned geometry.
    def coverage(fields):
        n=0;worst=0.
        for f in fields:
            z=chart.project_sparse(f,max_outliers)
            if z is None:continue
            coeff,mask=z;actual=chart.expand_sparse(coeff,mask)
            e=float(np.max(abs(actual-free(f))))
            if e<=1e-10:n+=1;worst=max(worst,e)
        return n,worst
    fs,fe=coverage(fit);cs,ce=coverage(cal)
    accepted=fs>=.9*len(fit) and cs>=.9*len(cal)
    result=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,accepted,fe,ce,groups,proof,"",binding)
    result=Chart(calibration,epoch,route,p.mask,rank,p.mean,p.axes,accepted,fe,ce,groups,proof,result.computed(),binding)
    _issue_chart(result)
    require(result.current(),"concurrent calibration")
    return Result(result if accepted else None,tuple(rules),rank,fs,cs,len(fit),len(cal))
