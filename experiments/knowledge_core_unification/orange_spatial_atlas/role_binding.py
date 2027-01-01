"""A20: ordered role-conditioned phase binding and superposition.
32 complex HMT planes = 64 real payload. No source authorization.
"""
from dataclasses import dataclass
import numpy as np
from .geometry import immutable


def phases(x):
    v=np.asarray(x,dtype=float)
    if v.ndim<1 or v.shape[-1]!=64 or not np.isfinite(v).all():raise ValueError("finite HMT64 coordinates")
    z=v[...,::2]+1j*v[...,1::2];m=abs(z)
    if np.any(m<=1e-12):raise ValueError("zero phase is not invertible")
    return z/m

@dataclass(frozen=True,init=False,eq=False)
class RoleBinding:
    permutations:tuple
    def __init__(self,permutations):
        p=tuple(tuple(x)for x in permutations)
        if len(p)!=3 or any(len(x)!=32 or any(type(i)is not int for i in x) or set(x)!=set(range(32))for x in p):raise ValueError("three explicit role permutations")
        object.__setattr__(self,"permutations",p)
    @classmethod
    def seeded(cls,seed):
        rng=np.random.default_rng(seed)
        return cls(tuple(tuple(map(int,rng.permutation(32)))for _ in range(3)))

    def role(self,z,j):
        a=np.asarray(z)
        if type(j)is not int or not 0<=j<3 or a.shape[-1]!=32 or not np.isfinite(a).all() or np.any(abs(abs(a)-1)>1e-10):raise ValueError("unit complex phase and role")
        return a[...,self.permutations[j]]

    def bind(self,x):
        a=np.asarray(x)
        if a.shape[-2:]!=(3,32):raise ValueError("three role phasors")
        return self.role(a[...,0,:],0)*self.role(a[...,1,:],1)*self.role(a[...,2,:],2)

    def bundle(self,triples):
        a=np.asarray(triples)
        if a.ndim!=3 or not 1<=len(a)<=1024:raise ValueError("bounded triple bank")
        return self.bind(a).sum(0)

    def query(self,bundle,known,missing):
        if type(missing)is not int or missing not in (0,1,2) or type(known)is not dict or set(known)!={0,1,2}-{missing}:raise ValueError("exact two known roles")
        q=np.asarray(bundle,dtype=np.complex128)
        if q.shape!=(32,)or not np.isfinite(q).all():raise ValueError("finite 64D bundle")
        q=q.copy()
        for j in sorted(known):q*=np.conj(self.role(known[j],j))
        out=np.empty_like(q);out[list(self.permutations[missing])]=q
        return out

    @staticmethod
    def real(z):
        a=np.asarray(z);return np.stack((a.real,a.imag),axis=-1).reshape(a.shape[:-1]+(2*a.shape[-1],))
