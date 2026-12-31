"""Condition-triggered D-opt repair of an initially uniform source sample."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import vector
from ..y230.acquire import select,Selection

@dataclass(frozen=True)
class Hybrid:
    selection:Selection
    repairs:int
    condition_history:tuple


def choose(theta,candidates,budget,*,seed=0,ridge=1e-3):
    # Reuse the current input-only specification/validation from Y230.
    select(theta,candidates,1,'random',ridge=ridge,seed=seed)
    if type(budget) is not int or not 1<=budget<=len(candidates):raise ValueError('bounded budget')
    A=np.stack([vector(c.x,theta.width) for c in candidates])@theta.basis;r=theta.rank;G=ridge*np.eye(r)
    order=iter(np.random.default_rng(seed).permutation(len(A)));available=np.ones(len(A),bool);ids=[];history=[];repairs=0
    for step in range(budget):
        eig=np.linalg.eigvalsh(G);condition=float(eig[-1]/eig[0]);history.append(condition)
        if step>=r and condition>8:
            y=np.linalg.solve(G,A.T).T;score=np.sum(y*A,axis=1);score[~available]=-np.inf
            k=int(np.argmax(score));repairs+=1
        else:
            k=int(next(i for i in order if available[i]))
        ids.append(k);available[k]=False;G+=np.outer(A[k],A[k])
    e=np.linalg.eigvalsh(G)
    return Hybrid(Selection(tuple(ids),float(np.log(e).sum()),float(e[-1]/e[0]),float(e[0]),float(np.sum(1/e))),repairs,tuple(history))
