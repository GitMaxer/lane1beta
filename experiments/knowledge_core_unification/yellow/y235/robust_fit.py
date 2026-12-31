"""Experimental robust residual estimator. Exact external Memory owner retained."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory

@dataclass(frozen=True)
class FitInfo:
    iterations:int
    effective_n:float
    downweighted:int
    min_weight:float
    converged:bool


def fit(theta,rows):
    u=theta.basis;r=theta.rank;x=np.stack([p.x for p in rows]);y=np.stack([p.y for p in rows]);a=x@u;b=(y-x)@u
    regularizer=1e-8*np.eye(r)
    def solve(w):
        G=a.T@(w[:,None]*a);eig=np.linalg.eigvalsh(G)
        if eig[-1]<=1e-12 or eig[0]<=eig[-1]*1e-6:return None
        reg=G+regularizer;return np.linalg.solve(reg,a.T@(w[:,None]*b)),np.linalg.inv(reg)
    w=np.ones(len(a));initial=solve(w)
    if initial is None:return None,None
    R,ig=initial;converged=False
    for k in range(20):
        residual=np.linalg.norm(b-a@R,axis=1);delta=max(1e-8,1.5*float(np.median(residual)))
        w=np.minimum(1.,delta/np.maximum(residual,1e-12));ess=float(w.sum()**2/np.sum(w*w))
        if ess<max(r+1,len(w)*.5):return None,None
        next_fit=solve(w)
        if next_fit is None:return None,None
        new,ig=next_fit
        delta_fit=float(np.linalg.norm(new-R))
        if delta_fit<=1e-9*max(1.,np.linalg.norm(R)):converged=True;R=new;break
        R=new
    info=FitInfo(k+1,ess,int(np.sum(w<.99999)),float(w.min()),converged)
    # Fail closed if robust optimization did not settle to a usable bounded fit.
    if not converged and delta_fit>1e-6:return None,info
    return (R,ig,x,y),info


class RobustMemory(Memory):
    """Only _fit differs. Inherited acquisition, revocation, certify and read gates.

    This cannot authorize a fact; every original row is still evaluated by the
    existing unweighted worst-row validation. We never re-label a source.
    """
    def __init__(self,theta):super().__init__(theta);self.fit_info={}
    def _fit(self,rows):
        result,info=fit(self.theta,rows)
        if rows:self.fit_info[(rows[0].context,rows[0].role)]=info
        return result
