"""Cross-facet constraints learned with actual missing data. No zero imputation.
Each candidate uses only rows where ALL required facets were witnessed; CAL
uses independent groups and denominators. A partial chart never fills unknown.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from .manifold import Chart,evidence_panels,_issue_chart
from .coupled import _P,_R
from .restricted import restrict
from .memory import free

EPS=1e-9
@dataclass(frozen=True)
class Result:
    chart:Chart|None
    rules:tuple
    rank:int|None
    fit_compressible:int
    cal_compressible:int
    fit_total:int
    cal_total:int

def tensors(fields,axes):
    p=np.full((len(fields),len(axes),3),np.nan);l=np.full((len(fields),len(axes)),np.nan)
    index={i:j for j,i in enumerate(axes)}
    for n,f in enumerate(fields):
        for i,lev,x in f.rows:p[n,index[i]]=x;l[n,index[i]]=lev
    return p,l
def _prediction(x,terms):
    out=np.zeros((len(x),3))
    for src,p,w in terms:out+=w*np.einsum("ij,nj->ni",_P[p],x[:,src])
    return out
def _support(pred,target):
    valid=np.isfinite(pred).all(axis=1)&np.isfinite(target).all(axis=1)
    return int(np.sum(np.max(abs(pred[valid]-target[valid]),axis=1)<EPS)),int(valid.sum())
def _candidates(x,target):
    y=x[:,target];sources=[i for i in range(x.shape[1]) if i!=target]
    vectors=np.einsum("pij,naj->napi",_P,x[:,sources]).reshape(len(x),len(sources)*6,3).transpose(1,0,2)
    single=(None,0,0);pair=(None,0,0)
    for i,v in enumerate(vectors):
        hit,n=_support(v,y)
        if n>=24 and hit>=.5*n and hit>single[1]:single=(((sources[i//6],i%6,1.),),hit,n)
    for i,v in enumerate(vectors):
        for j in range(i+1,len(vectors)):
            if i//6==j//6:continue
            u=vectors[j];d=v-u;den=np.square(d).sum(1)
            valid=np.isfinite(d).all(1)&np.isfinite(y).all(1)&(den>1e-12)
            if valid.sum()<24:continue
            a=float(np.clip(np.median(np.sum((y[valid]-u[valid])*d[valid],axis=1)/den[valid]),0,1))
            if a<=1e-8 or a>=1-1e-8:continue
            hit,n=_support(a*v+(1-a)*u,y)
            if n>=24 and hit>=.5*n and hit>pair[1]:
                pair=(((sources[i//6],i%6,a),(sources[j//6],j%6,1-a)),hit,n)
    return single,pair

def fit_partial(calibration,location,predicate,*,max_outliers=1):
    require(type(max_outliers)is int and 0<=max_outliers<=2,"bounded residual limit")
    location,epoch,fit,cal,groups,pins=evidence_panels(calibration,location,predicate,same_mask=False)
    mask=0
    for f in fit:mask|=f.mask
    axes=[i for i in range(64) if mask>>i&1];x,l=tensors(fit,axes);y,m=tensors(cal,axes)
    dim=3*len(axes);constraints=[];rules=[]
    for target in range(len(axes)):
        for terms,fs,fn in _candidates(x,target):
            if terms is None:continue
            cs,cn=_support(_prediction(y,terms),y[:,target])
            if cn>=12 and cs>=.45*cn:
                c=np.zeros((2,dim));c[:,3*target:3*target+2]=np.eye(2)
                for src,p,w in terms:c[:,3*src:3*src+2]-=w*_R[p]
                constraints.extend(c);rules.append(dict(kind="orientation",target=axes[target],terms=tuple((axes[s],p,w) for s,p,w in terms),
                                                        fit=fs,fit_observed=fn,cal=cs,cal_observed=cn))
        best=None
        for j in range(len(axes)):
            if j==target:continue
            k=np.isfinite(l[:,j])&np.isfinite(l[:,target]);n=int(k.sum());fs=int(np.sum(l[k,j]==l[k,target]))
            if n>=24 and fs>=.5*n and (best is None or fs>best[0]):best=(fs,n,j)
        if best is not None:
            fs,fn,j=best;k=np.isfinite(m[:,j])&np.isfinite(m[:,target]);cn=int(k.sum());cs=int(np.sum(m[k,j]==m[k,target]))
            if cn>=12 and cs>=.45*cn:
                c=np.zeros(dim);c[3*target+2]=1;c[3*j+2]=-1;constraints.append(c)
                rules.append(dict(kind="level",target=axes[target],source=axes[j],fit=fs,fit_observed=fn,cal=cs,cal_observed=cn))
    if not constraints:return Result(None,tuple(rules),None,0,0,len(fit),len(cal))
    _,sv,v=np.linalg.svd(np.asarray(constraints),full_matrices=True);rank=dim-int(np.count_nonzero(sv>1e-8))
    if not 0<rank<dim:return Result(None,tuple(rules),rank,0,0,len(fit),len(cal))
    a=v[-rank:].T;mean=np.zeros(dim);route=location+(predicate,*calibration.roles[predicate])
    proof=sha256(encode([calibration._owner.namespace,pins,"partial-consensus-v1",rules])).hexdigest()
    binding=(calibration._owner,calibration._atlas,epoch)
    p=Chart(calibration,epoch,route,mask,rank,mean.astype("<f8").tobytes(),a.astype("<f8").tobytes(),True,0.,0.,groups,proof,"",binding)
    chart=Chart(calibration,epoch,route,mask,rank,p.mean,p.axes,True,0.,0.,groups,proof,p.computed(),binding)
    # Private provisional chart for deterministic restrictions during FIT/CAL;
    # never returned as a qualified result before the final coverage gate.
    _issue_chart(chart)
    restrictions={}
    def coverage(fields):
        n=0;worst=0.
        for f in fields:
            if f.mask not in restrictions:restrictions[f.mask]=restrict(chart,f.mask)
            c=restrictions[f.mask]
            if c is None:continue
            z=c.project_sparse(f,max_outliers)
            if z is None:continue
            coeff,r=z;e=float(np.max(abs(c.expand_sparse(coeff,r)-free(f))))
            if e<=1e-10:n+=1;worst=max(worst,e)
        return n,worst
    fs,fe=coverage(fit);cs,ce=coverage(cal)
    # This gate qualifies exact compression of observed subsets, not hidden
    # levels/facets or full joint acquisition. Full fallback remains mandatory.
    accepted=fs>=.7*len(fit) and cs>=.7*len(cal)
    p=Chart(calibration,epoch,route,mask,rank,chart.mean,chart.axes,accepted,fe,ce,groups,proof,"",binding)
    r=Chart(calibration,epoch,route,mask,rank,p.mean,p.axes,accepted,fe,ce,groups,proof,p.computed(),binding)
    _issue_chart(r)
    require(r.current(),"concurrent calibration")
    return Result(r if accepted else None,tuple(rules),rank,fs,cs,len(fit),len(cal))
