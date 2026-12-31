"""Target/protected uncertainty acquisition with bounded per-role quota."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,vector,hashparts
from ..y230.acquire import select
from ..y232.uncertainty import fit_cov
from ..y236.goal import goal_matrices

@dataclass(frozen=True)
class Choice:
    selected:tuple
    allocation:tuple
    target_before:float
    target_after:float
    protected_before:float
    protected_after:float
    pins:tuple


def choose_balanced(memory,context,candidates,queries,protected,budget=16,*,quota=4,weight=.4):
    if type(memory) is not Memory or type(budget) is not int or type(quota) is not int or quota<0 or quota*len(candidates)>budget or not 1<=budget<=256 or not 0<=weight<=1:raise ValueError('bounded protective allocation')
    C,F=goal_matrices(memory,context,queries);P,PF=goal_matrices(memory,context,protected);roles=tuple(sorted(candidates));u=memory.theta.basis;r=memory.theta.rank
    if not (set(C)|set(P)).issubset(roles):raise ValueError('candidate role mismatch')
    G={};A={};available={};alloc=dict.fromkeys(roles,0);pins=[];seen=set()
    for k in roles:
        cand=candidates[k];select(memory.theta,cand,1,'random');src={c.source for c in cand};grp={c.group for c in cand};cp={hashparts(vector(c.x,memory.theta.width)) for c in cand}
        if seen&(src|grp|cp) or src&(memory._fit_sources|memory._valid_sources) or grp&(memory._fit_groups|memory._valid_groups) or cp&(memory._fit_cues|memory._valid_cues):raise ValueError('new independent cues')
        seen.update(src|grp|cp);f=F.get(k) or PF.get(k) or fit_cov(memory,context,k)
        if f is None:raise ValueError('unqualified role')
        pins.append((k,f[0].memory_pin));a=np.stack([p.x@u for p in memory.active(context,k)]);G[k]=a.T@a+1e-8*np.eye(r);A[k]=np.stack([c.x@u for c in cand]);available[k]=np.ones(len(cand),bool)
        if len(cand)<quota:raise ValueError('quota unavailable')
        C.setdefault(k,np.zeros((r,r)));P.setdefault(k,np.zeros((r,r)))
    def obj(M):return sum(float(np.trace(np.linalg.solve(G[k],M[k]))) for k in roles)
    t0=obj(C);p0=obj(P);mix={k:C[k]/max(t0,1e-15)+weight*P[k]/max(p0,1e-15) for k in roles};selected=[]
    for i in range(budget):
        owed=sum(max(0,quota-alloc[k]) for k in roles)
        ks=[k for k in roles if available[k].any() and (budget-i>owed or alloc[k]<quota)]
        if not ks:raise ValueError('insufficient candidate observations')
        best=None
        for k in ks:
            y=np.linalg.solve(G[k],A[k].T).T;lev=np.sum(A[k]*y,axis=1);gain=np.einsum('ni,ij,nj->n',y,mix[k],y)/(1+lev);gain[~available[k]]=-np.inf;j=int(np.argmax(gain));cand=(float(gain[j]),k,j)
            if best is None or cand>best:best=cand
        _,k,j=best;selected.append((k,j));available[k][j]=False;alloc[k]+=1;G[k]+=np.outer(A[k][j],A[k][j])
    if any(memory.memory_pin(context,k)!=p for k,p in pins):raise ValueError('stale plan')
    return Choice(tuple(selected),tuple(sorted(alloc.items())),t0,obj(C),p0,obj(P),tuple(pins))
