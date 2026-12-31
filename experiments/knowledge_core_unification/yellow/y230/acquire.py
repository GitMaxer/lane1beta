"""Input-only acquisition design for the learned residual subspace; no y parameter."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Theta,vector,name,hashparts

@dataclass(frozen=True,eq=False)
class Candidate:
    source:str
    group:str
    x:np.ndarray

@dataclass(frozen=True)
class Selection:
    indices:tuple
    logdet:float
    condition:float
    min_eigenvalue:float
    trace_inverse:float


def select(theta,candidates,budget,mode='D',*,ridge=1e-3,seed=0):
    if type(theta) is not Theta or type(candidates) is not tuple or not 1<=len(candidates)<=4096 or type(budget) is not int or not 1<=budget<=len(candidates) or mode not in ('D','A','random') or not 1e-8<=ridge<=1.:raise ValueError('bounded candidate pool/design')
    if any(type(c) is not Candidate for c in candidates):raise ValueError('candidate x only')
    ids=[name(c.source) for c in candidates];groups=[name(c.group) for c in candidates];X=np.stack([vector(c.x,theta.width) for c in candidates]);pins=[hashparts(x) for x in X]
    if any(len(set(v))!=len(v) for v in (ids,groups,pins)) or set(ids)&set(theta.sources) or set(groups)&set(theta.groups) or set(pins)&set(theta.cue_pins):raise ValueError('source/group/cue-disjoint candidates')
    a=X@theta.basis;r=theta.rank;G=ridge*np.eye(r);selected=[];available=np.ones(len(X),dtype=bool)
    order=np.random.default_rng(seed).permutation(len(X)) if mode=='random' else ()
    for i in range(budget):
        if mode=='random':idx=int(order[i])
        else:
            y=np.linalg.solve(G,a.T).T;lev=np.sum(a*y,axis=1)
            gain=lev if mode=='D' else np.sum(y*y,axis=1)/(1+lev)
            gain[~available]=-np.inf
            idx=int(np.argmax(gain))
        selected.append(idx);available[idx]=False;G+=np.outer(a[idx],a[idx])
    eig=np.linalg.eigvalsh(G)
    return Selection(tuple(selected),float(np.log(eig).sum()),float(eig[-1]/eig[0]),float(eig[0]),float(np.sum(1/eig)))
