"""Bounded progressive interval-coordinate reading; no HKB/physical authority."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .interval_facet_geometry import Envelope,envelope_membership,_vertex_min

@dataclass(frozen=True)
class PrecisionStage:
    budget:int
    logical_bits:int
    state:int
    callbacks:int
    precision:tuple
    execution_permitted:bool=field(default=False,init=False)

def _static(region,centers,weights):
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    linear=A.max(-1)-A.min(-1)
    ball=np.max(np.maximum(centers**2,(1-centers)**2),axis=-1)*weights
    rows=np.concatenate((linear,ball))
    rows=rows/np.maximum(rows.sum(-1,keepdims=True),1e-12)
    return rows.sum(0),A

def choose_precision(region,centers,weights,current,bits,decision,*,policy,count):
    """Pure selector sees only already-read intervals, never future codes."""
    k=np.asarray(bits,dtype=np.int64)
    if type(count)is not int or not 1<=count<=len(k)or policy not in ('uniform','static','active'):raise ValueError('bounded facet refinement')
    if not isinstance(current,Envelope)or current.logical_bits!=3*int(k.sum())or k.shape!=(len(current.lo),)or(k<0).any()or(k>8).any():raise ValueError('current precision inventory')
    static,A=_static(region,centers,weights)
    if policy=='uniform':score=-k.astype(float)+static/(1.+float(static.max()))*.01
    elif policy=='static':score=static*2.**(-k)
    else:
        lo,hi=current.lo,current.hi
        lmin=_vertex_min(A,lo,hi);lmax=-_vertex_min(-A,lo,hi)
        lr=np.maximum(0,lmax-lmin)
        blo=np.maximum(np.maximum(lo-centers,centers-hi),0.)**2
        bhi=np.maximum((lo-centers)**2,(hi-centers)**2)
        br=np.maximum(0,bhi-blo).sum(-1)*weights
        widths=np.concatenate((lr,lr,br),axis=0)
        lower=np.asarray((*decision.linear_lower,*decision.ball_lower));upper=np.asarray((*decision.linear_upper,*decision.ball_upper))
        active=(lower<=0)&(upper>=0)
        # Fraction of the present envelope on the potentially violating
        # side, not a probability. It prioritizes narrowing unresolved
        # constraints which could yield a strict exclusion.
        fraction=np.clip(upper/np.maximum(upper-lower,1e-15),0.,1.)
        impact=widths/np.maximum(widths.sum(-1,keepdims=True),1e-12)
        score=np.sum(impact*(active*(.1+fraction))[:,None],axis=0)
        score+=1e-9*static*2.**(-k)
    score=np.where(k<8,score,-np.inf)
    order=np.argsort(-score,kind='stable')
    return tuple(int(i)for i in order[:count]if k[i]<8)

def progressive_read(read,region,centers,radii,*,budgets,weights=None,policy='uniform',round_facets=3):
    """read(tuple bits)->Envelope, prefix observations only, bounded work."""
    d=region.dim//2
    if type(budgets)is not tuple or not 1<=len(budgets)<=16 or any(type(b)is not int or not 3*d<=b<=24*d or b%3 for b in budgets)or tuple(sorted(set(budgets)))!=budgets:raise ValueError('ordered bounded logical budgets')
    if type(round_facets)is not int or not 1<=round_facets<=d or policy not in ('uniform','static','active'):raise ValueError('bounded refinement policy')
    c=np.asarray(centers,dtype=np.float64).copy();r=np.asarray(radii,dtype=np.float64).copy()
    w=np.ones(d)if weights is None else np.asarray(weights,dtype=np.float64).copy()
    k=np.ones(d,dtype=np.int64);calls=0;envelope=None
    def obtain(old):
        nonlocal calls
        e=read(tuple(map(int,k)));calls+=1
        if type(e)is not Envelope or e.lo.shape!=(d,3)or e.logical_bits!=3*int(k.sum()):raise ValueError('incorrect prefix response')
        if old is not None and ((e.lo<old.lo-1e-15).any()or(e.hi>old.hi+1e-15).any()):raise ValueError('non-nested precision response')
        return e,envelope_membership(region,c,r,e,weights=w)
    envelope,decision=obtain(None);stages=[]
    for budget in budgets:
        while decision.state==0 and 3*k.sum()<budget:
            count=min(round_facets,budget//3-int(k.sum()))
            indices=choose_precision(region,c,w,envelope,k,decision,policy=policy,count=count)
            if not indices:break
            k[list(indices)]+=1
            envelope,decision=obtain(envelope)
        stages.append(PrecisionStage(budget,3*int(k.sum()),decision.state,calls,tuple(map(int,k))))
    return tuple(stages)
