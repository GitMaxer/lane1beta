"""Independent connected-component projection on a separable FPE manifold.
A changed noisy point is not a source correction; this API merely refreshes
candidate geometry and never mutates observed M. Component structure is
derived from the chart's actual support graph, not declared slot labels.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .geometry import immutable
from .manifold_cleanup import ManifoldCleanup

@dataclass(frozen=True)
class FactorProjection:
    chart:str
    observed:np.ndarray
    coordinates:np.ndarray
    code:np.ndarray
    recomputed:int
    authority:bool=False
    execution_permitted:bool=False

class FactorManifold:
    def __init__(self,chart):
        self.base=ManifoldCleanup(chart);w=self.base.omega;d=w.shape[1];groups=[{k}for k in range(d)]
        for row in w:
            keys=set(np.flatnonzero(row).tolist())
            if not keys:continue
            joined=[g for g in groups if g&keys]
            groups=[g for g in groups if not g&keys]+[set.union(*joined)]
        parts=[]
        for group in sorted(groups,key=min):
            ix=np.array(sorted(group),dtype=int);rows=np.flatnonzero(np.any(w[:,ix]!=0,axis=1));parts.append((ix,rows))
        self.parts=tuple(parts);self.chart=chart
    def _project(self,c,prior=None):
        z=self.base._value(c);g=self.base.geometry;m=self.base;a=m.a;w=m.omega
        observed=immutable(np.asarray(c,dtype=float))
        center=m.anchor(observed)
        if prior is not None:
            if type(prior)is not FactorProjection or prior.chart!=self.chart.id or prior.authority is not False or prior.execution_permitted is not False or prior.observed.shape!=observed.shape or not np.isfinite(prior.observed).all():raise ValueError("matching candidate receipt")
            if not np.array_equal(prior.code,self.chart.encode(prior.coordinates)):raise ValueError("noncanonical prior projection")
            x=prior.coordinates.copy()
            changed=np.any(prior.observed.reshape(-1,2).view('uint64')!=observed.reshape(-1,2).view('uint64'),axis=1)
        else:x=center.copy();changed=np.ones(len(w),bool)
        count=0
        for ix,rr in self.parts:
            if not changed[rr].any():continue
            count+=1;W=w[np.ix_(rr,ix)];A=a[rr];Z=z[rr];axes=[g.axes[k]for k in ix]
            x0=center[ix];mid=np.array([(q.low+q.high)/2 for q in axes])
            guesses=[x0,mid.copy(),mid.copy()]
            for i,q in enumerate(axes):
                if q.cyclic:guesses[1][i]=x0[i]+q.span/3;guesses[2][i]=x0[i]-q.span/3
            # Duplicate guesses avoided for nonperiodic group.
            guesses=[v for i,v in enumerate(guesses)if not any(np.array_equal(v,r)for r in guesses[:i])]
            def obj(x):
                p=W@x;co=np.cos(p);si=np.sin(p);dr=A*co-Z.real;di=A*si-Z.imag
                return float(dr@dr+di@di),2*W.T@(A*(-dr*si+di*co))
            best=None
            for v in guesses:
                bounds=[(v[i]-q.span,v[i]+q.span)if q.cyclic else(q.low,q.high)for i,q in enumerate(axes)]
                r=minimize(obj,v,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':96,'ftol':1e-13,'gtol':1e-9})
                if np.isfinite(r.fun)and(np.isfinite(r.x).all())and(best is None or r.fun<best[0]):best=(float(r.fun),r.x)
            if best is None:raise ValueError("no finite factor candidate")
            x[ix]=best[1]
        x=g.coordinates(x)
        # Exact source plane values are canonical recalculation. For a
        # component unchanged input gives same x and thus same bytes.
        return FactorProjection(self.chart.id,observed,immutable(x),immutable(self.chart.encode(x)),count)
    def project(self,c):return self._project(c)
    def update(self,previous,c):return self._project(c,previous)
