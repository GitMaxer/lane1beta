"""Bounded acquisition policy on existing residual M; selection sees only x."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,Theta,vector
from ..y230.acquire import Candidate,select
BUDGETS=(16,24,40,64)

@dataclass(frozen=True)
class Checkpoint:
    budget:int
    admitted:bool
    condition:float
    proxy:float
    stop:bool
    mode:str


def policy_mode(theta,candidates):
    if type(theta) is not Theta or type(candidates) is not tuple or not candidates or any(type(c) is not Candidate for c in candidates):raise ValueError('input-only candidate geometry')
    a=np.stack([vector(c.x,theta.width) for c in candidates])@theta.basis
    e=np.linalg.eigvalsh(a.T@a+1e-3*np.eye(theta.rank));condition=float(e[-1]/e[0])
    return ('D' if condition>8 else 'random'),condition


def error_proxy(theta,cert,validation):
    if cert is None or not cert.passed:return float('inf')
    a=np.stack([p.x@theta.basis for p in validation]);b=np.stack([(p.y-p.x)@theta.basis for p in validation]);r=b-a@cert.matrix
    sigma2=float(np.mean(r*r));signal=float(np.mean(np.sum(b*b,axis=1)))
    return sigma2*float(np.trace(cert.inv_gram))/max(signal,1e-12)


def learn(memory,context,role,candidates,pairs_by_index,validation_sets,*,seed=0):
    """Simulated external acquisition: candidate index is selected before its pair is used.

    This API accepts a prepared authorized local observation pool. In a real
    system the chosen index would request an observation; it grants no authority.
    Validation cohorts must be independent declarations, not reused held data.
    """
    if type(memory) is not Memory or len(candidates)!=len(pairs_by_index) or len(validation_sets)!=len(BUDGETS) or len(candidates)<BUDGETS[-1]:raise ValueError('bounded acquisition/validation pool')
    mode,condition=policy_mode(memory.theta,candidates)
    selected=select(memory.theta,candidates,BUDGETS[-1],mode,seed=seed).indices
    # Verify selected source binding only when consuming an observation.
    seen=set();history=[];previous=0
    for n,val in zip(BUDGETS,validation_sets,strict=True):
        groups={p.group for p in val};sources={p.source for p in val};pins={p.cue_pin for p in val};cohort=groups|sources|pins
        if len(groups)!=len(val) or len(sources)!=len(val) or len(pins)!=len(val) or seen&cohort:raise ValueError('distinct validation cohorts')
        seen.update(cohort)
        for i in selected[previous:n]:
            c=candidates[i];p=pairs_by_index[i]
            if p.context!=context or p.role!=role or p.source!=c.source or p.group!=c.group or not np.array_equal(p.x,c.x):raise ValueError('candidate/observation mismatch')
            if memory.acquire(p) is None:raise ValueError('owner refused external observation')
        previous=n
        design=select(memory.theta,candidates,n,mode,seed=seed)
        cert=memory.certify(context,role,val);proxy=error_proxy(memory.theta,cert,val)
        passed=bool(cert and cert.passed);stop=passed and design.condition<=8 and proxy<=7e-4
        history.append(Checkpoint(n,passed,design.condition,proxy,stop,mode))
        if stop:break
    return condition,tuple(history)
