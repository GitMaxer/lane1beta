"""Query-conditioned input-only acquisition design on current learned residual M."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,vector,name,hashparts
from ..y230.acquire import Candidate,select
from ..y232.uncertainty import fit_cov,jacobians

@dataclass(frozen=True)
class Decision:
    selected:tuple
    prior:float
    predicted_after:float
    allocation:tuple
    pins:tuple


def goal_matrices(memory,context,queries):
    if type(memory) is not Memory or type(queries) is not tuple or not 1<=len(queries)<=512:raise ValueError('bounded unlabeled queries')
    context=name(context);u=memory.theta.basis;K=u.T@u;Ki=np.linalg.inv(K);r=len(K);C={};fits={};admitted=0
    for x,path in queries:
        q=vector(x,memory.theta.width)
        if type(path) is not tuple or not 1<=len(path)<=64:raise ValueError('bounded ordered path')
        for role in path:
            if role not in fits:
                f=fit_cov(memory,context,role)
                if f is None:raise ValueError('path has unqualified current relation')
                fits[role]=f;C[role]=np.zeros((r,r))
        if memory.compose(q,context,path)[-1].vector is None:continue
        admitted+=1
        a=q@u;end,J=jacobians(a,K,{k:v[0].matrix for k,v in fits.items()},path);diff=end-a
        den=max(float(diff@Ki@diff),1e-4)
        for k,j in J.items():
            _,_,S=fits[k];j=j.reshape(r,r,r)
            C[k]+=np.einsum('ab,aij,jl,bml->im',Ki,j,S,j,optimize=True)/den
    if not admitted:raise ValueError('no supported design trajectory')
    return {k:(v+v.T)/(2*admitted) for k,v in C.items()},fits


def choose(memory,context,candidates,queries,budget,mode='goal',*,seed=0):
    if type(memory) is not Memory or type(candidates) is not dict or not candidates or mode not in ('goal','D_global','D_equal','random_equal') or type(budget) is not int or not 1<=budget<=256:raise ValueError('bounded current acquisition plan')
    C,fits=goal_matrices(memory,context,queries);roles=tuple(sorted(candidates));u=memory.theta.basis;r=memory.theta.rank
    # Candidate role may not be currently requested; zero goal contribution but valid D baseline.
    G={};A={};available={};random_order={};alloc=dict.fromkeys(roles,0);pins=[];seen=set()
    for j,k in enumerate(roles):
        cand=candidates[k];select(memory.theta,cand,1,'random',seed=seed+j)
        ids={c.source for c in cand};groups={c.group for c in cand};cp={hashparts(vector(c.x,memory.theta.width)) for c in cand}
        if seen&(ids|groups|cp) or ids&(memory._fit_sources|memory._valid_sources) or groups&(memory._fit_groups|memory._valid_groups) or cp&(memory._fit_cues|memory._valid_cues):raise ValueError('new independent cues')
        seen.update(ids|groups|cp)
        f=fits.get(k) or fit_cov(memory,context,k)
        if f is None:raise ValueError('unqualified candidate role')
        fits[k]=f;C.setdefault(k,np.zeros((r,r)));pins.append((k,f[0].memory_pin))
        x=np.stack([p.x@u for p in memory.active(context,k)]);G[k]=x.T@x+1e-8*np.eye(r)
        A[k]=np.stack([c.x@u for c in cand]);available[k]=np.ones(len(cand),bool);random_order[k]=iter(np.random.default_rng(seed+j*173).permutation(len(cand)))
    if not set(C).issubset(roles) or budget>sum(len(candidates[k]) for k in roles):raise ValueError('candidate pool mismatch')
    def objective():return sum(float(np.trace(np.linalg.solve(G[k],C[k]))) for k in roles)
    prior=objective();selected=[]
    for i in range(budget):
        if mode in ('D_equal','random_equal'):
            k=min((k for k in roles if available[k].any()),key=lambda k:(alloc[k],k));ks=(k,)
        else:ks=tuple(k for k in roles if available[k].any())
        if mode=='random_equal':k=ks[0];idx=int(next(j for j in random_order[k] if available[k][j]))
        else:
            best=None
            for k in ks:
                y=np.linalg.solve(G[k],A[k].T).T;lev=np.sum(A[k]*y,axis=1)
                gain=np.einsum('ni,ij,nj->n',y,C[k],y)/(1+lev) if mode=='goal' else np.log1p(lev)
                gain[~available[k]]=-np.inf;j=int(np.argmax(gain));candidate=(float(gain[j]),k,j)
                if best is None or candidate>best:best=candidate
            _,k,idx=best
        available[k][idx]=False;G[k]+=np.outer(A[k][idx],A[k][idx]);alloc[k]+=1;selected.append((k,idx))
    if any(memory.memory_pin(context,k)!=p for k,p in pins):raise ValueError('stale acquisition plan')
    return Decision(tuple(selected),prior,objective(),tuple(sorted(alloc.items())),tuple(pins))
