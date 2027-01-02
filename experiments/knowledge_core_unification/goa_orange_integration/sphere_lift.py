"""Deterministic stereographic role lift into the existing 64D layout.

For x in R^d, phi(x)=(2x/(1+||x||²), (1-||x||²)/(1+||x||²)).
Unit norm; within supported finite radii, chord distance varies by the exact
stereographic kernel, not arbitrary random phase aliases. Large radii
approach the same pole; this is a hypothesis geometry, not an absolute
metric guarantee or learned semantic code. ZAP/native authority unchanged.
"""
from dataclasses import dataclass
import numpy as np
from ziwago.memory.native_knowledge_core import HarmonicCode,Layout

@dataclass(frozen=True)
class StereographicRoles:
    layout:Layout
    scales:tuple[float,...]

    def __post_init__(self):
        s=tuple(float(x)for x in self.scales)
        if len(s)!=3 or not all(np.isfinite(x)and x>0 for x in s):raise ValueError('positive scale per role')
        object.__setattr__(self,'scales',s)

    def lift(self,features):
        x=np.asarray(features,dtype=np.float64)
        if x.ndim!=2 or len(x)!=3 or not np.isfinite(x).all() or any(x.shape[1]+1>d for d in self.layout.roles):raise ValueError('valid typed role features required')
        out=[]
        for row,d,scale in zip(x,self.layout.roles,self.scales):
            v=row/scale;norm=float(v@v)
            if not np.isfinite(norm) or norm>1e12:raise ValueError('beyond supported stereographic chart radius')
            den=1.+norm;y=np.zeros(d,dtype=np.float64);y[:len(v)]=2.*v/den;y[len(v)]=(1.-norm)/den;out.append(y)
        return HarmonicCode.from_fields(self.layout,out)
