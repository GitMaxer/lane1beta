"""Detached HC3 source residual factors using shared-role sensitivities."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import freeze,vector
from ..y232.uncertainty import UncertaintyPlan,jacobians


def hc3(memory,context,role,cert):
    u=memory.theta.basis;rows=memory.active(context,role);a=np.stack([p.x@u for p in rows]);b=np.stack([(p.y-p.x)@u for p in rows]);e=b-a@cert.matrix;g=a@cert.inv_gram;h=np.sum(g*a,axis=1)
    if np.any(h>=1-1e-8):return None
    factors=np.einsum('ni,nj->nij',g,e/(1-h)[:,None]).reshape(len(a),-1)
    return freeze(factors)


def factor_covariance(J,factors):
    n=next(iter(J.values())).shape[0];out=np.zeros((n,n))
    for k,j in J.items():
        z=j@factors[k].T;out+=z@z.T
    return out

@dataclass(frozen=True,eq=False)
class RobustReceipt:
    original:object
    robust_score:float|None
    scaled_score:float|None
    execution_permitted:bool=False

@dataclass(frozen=True,eq=False)
class RobustPlan:
    classic:UncertaintyPlan
    factors:tuple
    scales:tuple

    @classmethod
    def compile(cls,memory,context,roles,calibration):
        p=UncertaintyPlan.compile(memory,context,roles,calibration)
        if p is None:return None
        keys=tuple(dict.fromkeys(roles));u=memory.theta.basis;factors=[];scales=[]
        for k,c,(_,S) in zip(keys,p.certs,p.covs,strict=True):
            F=hc3(memory,context,k,c)
            if F is None:return None
            ratios=[];obs=float(np.trace(p.Ki@S))
            for row in calibration[k]:
                x=row.x;a=x@u;pred=x+(a@c.matrix)@u.T;err=(row.y-pred)@u
                B=np.kron(a.reshape(1,-1),p.K);z=B@F.T;var=float(np.trace(p.Ki@(z@z.T)))
                ratios.append(float(err@p.Ki@err)/max(var+obs,1e-15))
            factors.append(F);scales.append(max(1.,float(np.quantile(ratios,.9))))
        return cls(p,tuple(factors),tuple(scales))

    def evaluate(self,x):
        p=self.classic;r=p.evaluate(x)
        if r.prediction is None:return RobustReceipt(r,None,None)
        if not p.current():return RobustReceipt(p.evaluate(x),None,None)
        q=vector(x,p.owner.theta.width);keys=tuple(dict.fromkeys(p.roles));R={k:c.matrix for k,c in zip(keys,p.certs,strict=True)}
        _,J=jacobians(q@p.owner.theta.basis,p.K,R,p.roles);F=dict(zip(keys,self.factors,strict=True));scaled={k:f*np.sqrt(s) for k,f,s in zip(keys,self.factors,self.scales,strict=True)}
        a=factor_covariance(J,F);b=factor_covariance(J,scaled);den=max(float(np.sum((r.prediction-q)**2)),1e-12)
        if not p.current():return RobustReceipt(p.evaluate(x),None,None)
        return RobustReceipt(r,max(0.,float(np.trace(p.Ki@a)))/den,max(0.,float(np.trace(p.Ki@b)))/den)
