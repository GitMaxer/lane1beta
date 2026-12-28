"""Experimental native one-event soft mutual-information surrogate.

Not partial information decomposition or the external Infomorphic training
algorithm. Track bounded per-neuron soft binary statistics from actual source
and recurrent field; optionally add a polarity-preserving information term to
the native local logistic proposal.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import math
import torch

_SCOPE=ContextVar("cam_ca3_information",default=None)

def information_update(count,positive,xi,field,*,decay=.95,beta=2.,strength=.5):
    if (type(count) is not torch.Tensor or type(positive) is not torch.Tensor or count.dtype!=torch.float64 or positive.dtype!=torch.float64
        or count.shape!=positive.shape or count.ndim!=2 or count.shape[0]!=2 or field.shape!=xi.shape or xi.ndim!=1
        or count.shape[1]!=xi.numel() or xi.dtype!=torch.float32 or field.dtype!=torch.float32
        or not bool(torch.isfinite(count).all() and torch.isfinite(positive).all() and torch.isfinite(field).all())
        or not bool(((xi==1)|(xi==-1)).all()) or not bool(((positive>0)&(positive<count)).all())
        or not .9<=decay<1. or not 1<=beta<=4 or not 0<=strength<=1):
        raise ValueError("Bounded soft local information statistics")
    y=(xi>0).long();cols=torch.arange(len(xi));p=torch.sigmoid(beta*field.double())
    c=count*decay;s=positive*decay
    c[y,cols]+=1.;s[y,cols]+=p
    C=c.sum(0);q=s.sum(0)/C;conditional=s/c
    # q and conditional are strictly interior because prior masses remain.
    def entropy(a):return -(a*a.log()+(1.-a)*torch.log1p(-a))
    def hprime(a):return torch.log1p(-a)-a.log()
    mutual=entropy(q)-((c/C[None,:])*entropy(conditional)).sum(0)
    # Exact per-observation derivative of MI multiplied by effective mass C;
    # then chain through the local recurrent firing proxy p=sigmoid(beta f).
    information=beta*p*(1.-p)*(hprime(q)-hprime(conditional[y,cols]))
    supervised=beta*(y.double()-p)
    contribution=(strength*information).clamp(-.25*supervised.abs(),.25*supervised.abs())
    return c,s,supervised,information,supervised+contribution,mutual

@contextmanager
def information_writer_trial(owner,*,strength=.5,disposable=False):
    from .cam_ca3_auto_writer import _SCOPE as native
    from .cam_ca3_subspace import _SCOPE as subspace
    st=native.get()
    if (disposable is not True or _SCOPE.get() is not None or subspace.get() is not None or st is None or st["owner"] is not owner
        or st["policy"].mode!="logistic" or st["rows"] or st["pending"] is not None or type(strength) not in (int,float)
        or not math.isfinite(strength) or not 0<=strength<=1 or owner.n_stored!=0):
        raise ValueError("Exact fresh native local information writer scope")
    n=owner.w_ca3.shape[0];rows=[];s=dict(owner=owner,count=torch.ones(2,n,dtype=torch.float64),positive=torch.full((2,n),.5,dtype=torch.float64),
        strength=float(strength),rows=rows)
    token=_SCOPE.set(s)
    try:
        yield rows
        if len(rows)!=len(st["rows"]):raise RuntimeError("Incomplete native local information observations")
    finally:_SCOPE.reset(token)

def information_delta_if_scoped(owner,xi,logistic_delta):
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner:return None
    from .cam_ca3_auto_writer import _SCOPE as native
    from ziwago.organism.trainer_handoff import data_sha256
    outer=native.get()
    if outer is None or outer["owner"] is not owner or outer["pending"] is None or outer["pending"]["tick"]!=owner.tick_n:
        raise RuntimeError("Actual native local information writer source required")
    field=owner.w_ca3@xi
    c,p,sup,info,g,mi=information_update(s["count"],s["positive"],xi,field,strength=s["strength"])
    s["count"],s["positive"]=c,p
    # Preserve the exact ordinary logistic comparison at zero strength.
    error=g.to(owner.w_ca3);n=xi.numel()
    delta=(torch.outer(error,xi)+torch.outer(xi,error))/(2*n)
    delta.fill_diagonal_(0.)
    if s["strength"]==0:delta=logistic_delta
    if not torch.equal(delta,delta.T) or not bool((delta.diag()==0).all()):raise RuntimeError("Native local information symmetry")
    s["rows"].append(dict(tick=owner.tick_n,source_sha256=data_sha256(xi),field_sha256=data_sha256(field),count_sha256=data_sha256(c),
        positive_sha256=data_sha256(p),statistics_bytes=(c.numel()+p.numel())*8,mean_soft_mi=float(mi.mean()),
        supervised_norm=float(sup.norm()),information_norm=float(info.norm()),actual_error_norm=float(g.norm()),delta_sha256=data_sha256(delta)))
    return delta
