"""Query-conditioned A-optimal source planning, no target/label input.

Minimize average conditional linear predictive variance proxy over explicit
observed query vectors: tr(C G^-1), C=mean(zq zq^T), G=ridge*I+sum(za za^T).
Exact greedy improvement from Sherman-Morrison; group-balanced quotas as
CSA24. This is a regularized design diagnostic, not noise or truth proof.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .anchor_acquisition import AcquisitionPlan,acquire_indices,METHODS
from .benchmark_wisdm_interspace import weights,moments

@dataclass(frozen=True)
class PredictiveAcquisitionPlan(AcquisitionPlan):
    query_rows:int
    query_bytes:int
    query_trace_before:float
    query_trace_after:float
    query_max_leverage:float
    marginal_gains:tuple[float,...]


def acquire_predictive_indices(X,groups,query,budget,*,method='a_opt',seed=0,ridge=.1):
    start=perf_counter();X=np.asarray(X,float);g=np.asarray(groups);query=np.asarray(query,float)
    if (X.ndim!=2 or not 1<=X.shape[1]<=128 or not 1<=len(X)<=4096 or g.shape!=(len(X),)
        or g.dtype.kind not in 'iu' or not np.isfinite(X).all() or query.ndim!=2 or query.shape[1]!=X.shape[1]
        or not 1<=len(query)<=4096 or not np.isfinite(query).all()or type(budget)is not int or not 1<=budget<=len(X)
        or method not in ('a_opt',*METHODS) or not np.isfinite(ridge)or ridge<=0):
        raise ValueError('bounded measured query-source geometry')
    mu,scale=moments(X,weights(g));Z=np.column_stack((np.ones(len(X)),(X-mu)/scale));Q=np.column_stack((np.ones(len(query)),(query-mu)/scale));d=Z.shape[1]
    C=Q.T@Q/len(Q);G=ridge*np.eye(d);inv=np.eye(d)/ridge;before=float(np.trace(C@inv));gains=[]
    if method=='a_opt':
        unique,gi=np.unique(g,return_inverse=True);counts=np.zeros(len(unique),int);available=np.ones(len(X),bool);selected=[];examined=0
        for _ in range(budget):
            minimum=min(counts[gi[available]]);cand=np.flatnonzero(available & (counts[gi]==minimum));examined+=len(cand)
            v=Z[cand];u=v@inv;den=1+np.einsum('ij,ij->i',u,v);gain=np.einsum('ij,jk,ik->i',u,C,u,optimize=True)/den
            # Stable tie: earliest exact caller inventory row. No target
            # labels or query-group labels enter the objective.
            k=int(np.argmax(gain));i=int(cand[k]);selected.append(i);gains.append(float(gain[k]));available[i]=False;counts[gi[i]]+=1
            u=inv@Z[i];G+=np.outer(Z[i],Z[i]);inv-=np.outer(u,u)/(1+Z[i]@u);inv=(inv+inv.T)*.5
        group_counts=tuple((int(k),int(c))for k,c in zip(unique,counts))
    else:
        control=acquire_indices(X,g,budget,method=method,seed=seed,ridge=ridge)
        selected=list(control.selected);group_counts=control.group_counts;examined=control.examined_candidates
        for i in selected:
            u=inv@Z[i];den=1+Z[i]@u;gains.append(float(u@C@u/den));G+=np.outer(Z[i],Z[i]);inv-=np.outer(u,u)/den;inv=(inv+inv.T)*.5
    # Independently recompute the final inverse and projected trace; refuse
    # nonpositive information matrix rather than report negative variance.
    solved=np.linalg.solve(G,Q.T).T;end=float(np.mean(np.einsum('ij,ij->i',Q,solved)))
    maxlev=float(np.max(np.einsum('ij,ij->i',Q,solved)));rank=int(np.linalg.matrix_rank(Z[selected]));cond=float(np.linalg.cond(G));sign,ld=np.linalg.slogdet(G)
    if sign!=1 or end<0 or abs((before-sum(gains))-end)>1e-8*max(1.,before):raise ArithmeticError('predictive design update verification')
    return PredictiveAcquisitionPlan(tuple(selected),group_counts,cond,float(ld),rank,len(X),X.nbytes,1000*(perf_counter()-start),examined,
                                     len(query),query.nbytes,before,end,maxlev,tuple(gains))
