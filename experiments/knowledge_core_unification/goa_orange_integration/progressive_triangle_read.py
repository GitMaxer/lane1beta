"""Bounded query-conditioned refinement of true nested triangle cells."""
from dataclasses import dataclass,field
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from .triangular_facet_geometry import TriangleEnvelope,triangle_membership

@dataclass(frozen=True)
class TriangleStage:
    budget:int
    logical_bits:int
    state:int
    callbacks:int
    depths:tuple
    execution_permitted:bool=field(default=False,init=False)

def _static(region,centers,w):
    A=region.a.reshape(len(region.lo),-1,2)@_SIMPLEX.T
    lr=A.max(-1)-A.min(-1)
    br=np.max(np.maximum(centers**2,(1-centers)**2),axis=-1)*w
    rr=np.concatenate((lr,br),axis=0);rr/=np.maximum(rr.sum(-1,keepdims=True),1e-12)
    return rr.sum(0),A

def choose_triangle_refinement(region,centers,w,cell,depths,decision,*,policy,count,available=None):
    k=np.asarray(depths,dtype=np.int64)
    if type(cell)is not TriangleEnvelope or tuple(k)!=cell.depths or type(count)is not int or not 1<=count<=len(k)or policy not in ('uniform','static','active'):raise ValueError('bounded triangle refinement')
    static,A=_static(region,centers,w)
    if policy=='uniform':score=-k.astype(float)+static/(1.+float(static.max()))*.01
    elif policy=='static':score=static*2.**(-k)
    else:
        v=cell.vertices
        az=np.einsum('rfc,fvc->rfv',A,v);lr=az.max(-1)-az.min(-1)
        # Exact max, conservative box min inside current oriented triangle
        # only for *priority* (not certification).
        vlo=v.min(1);vhi=v.max(1)
        lower=np.maximum(np.maximum(vlo-centers,centers-vhi),0.)**2
        upper=np.sum((v[None]-centers[:,:,None,:])**2,axis=-1).max(-1)
        br=np.maximum(0,upper-lower.sum(-1))*w
        widths=np.concatenate((lr,lr,br),axis=0)
        lower=np.asarray((*decision.linear_lower,*decision.ball_lower));upper=np.asarray((*decision.linear_upper,*decision.ball_upper))
        active=(lower<=0)&(upper>=0)
        fraction=np.clip(upper/np.maximum(upper-lower,1e-15),0.,1.)
        impact=widths/np.maximum(widths.sum(-1,keepdims=True),1e-12)
        score=np.sum(impact*(active*(.1+fraction))[:,None],axis=0)+1e-9*static*2.**(-k)
    mask=np.ones(len(k),dtype=bool)if available is None else np.asarray(available)
    if mask.shape!=k.shape or mask.dtype.kind!='b':raise ValueError('explicit available facet mask')
    score=np.where((k<16)&mask,score,-np.inf)
    return tuple(int(i)for i in np.argsort(-score,kind='stable')[:count]if k[i]<16 and mask[i])

def progressive_triangle_read(read,region,centers,radii,*,budgets,weights=None,policy='uniform',round_facets=3):
    d=region.dim//2
    if type(budgets)is not tuple or not 1<=len(budgets)<=16 or any(type(b)is not int or not 2*d<=b<=32*d or b%2 for b in budgets)or tuple(sorted(set(budgets)))!=budgets:raise ValueError('ordered bounded triangle budgets')
    if type(round_facets)is not int or not 1<=round_facets<=d or policy not in ('uniform','static','active'):raise ValueError('bounded triangle policy')
    c=np.asarray(centers,dtype=np.float64).copy();r=np.asarray(radii,dtype=np.float64).copy()
    w=np.ones(d)if weights is None else np.asarray(weights,dtype=np.float64).copy()
    k=np.ones(d,dtype=np.int64);calls=0
    def obtain(old):
        nonlocal calls
        e=read(tuple(map(int,k)));calls+=1
        if type(e)is not TriangleEnvelope or e.depths!=tuple(k):raise ValueError('incorrect triangle prefix')
        if old is not None and any((new>>(2*(a-b)))!=prior for new,prior,a,b in zip(e.codes,old.codes,e.depths,old.depths)):raise ValueError('non-nested triangle prefix')
        return e,triangle_membership(region,c,r,e,weights=w)
    cell,decision=obtain(None);stages=[]
    for budget in budgets:
        while decision.state==0 and 2*k.sum()<budget:
            count=min(round_facets,budget//2-int(k.sum()))
            indices=choose_triangle_refinement(region,c,w,cell,k,decision,policy=policy,count=count)
            if not indices:break
            k[list(indices)]+=1;cell,decision=obtain(cell)
        stages.append(TriangleStage(budget,2*int(k.sum()),decision.state,calls,tuple(map(int,k))))
    return tuple(stages)
