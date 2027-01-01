"""A21: nested role binding with exact 64D bands, no global normalization."""
from dataclasses import dataclass
import numpy as np
from .role_binding import RoleBinding

@dataclass(frozen=True)
class NestedBinding:
    bands:tuple
    @classmethod
    def seeded(cls,seed,n=8):
        if type(n)is not int or n not in (1,4,8):raise ValueError("64/256/512D")
        return cls(tuple(RoleBinding.seeded(seed+1009*i)for i in range(n)))
    def bundle(self,z):
        a=np.asarray(z)
        if a.ndim!=3 or a.shape[-2]!=3 or a.shape[-1]!=32*len(self.bands):raise ValueError("three nested role fields")
        return np.concatenate([b.bundle(a[...,32*i:32*(i+1)])for i,b in enumerate(self.bands)])
    def query(self,c,known,missing):
        a=np.asarray(c)
        if a.shape!=(32*len(self.bands),)or type(known)is not dict:raise ValueError("nested bundle")
        return np.concatenate([b.query(a[32*i:32*(i+1)],{j:np.asarray(z)[32*i:32*(i+1)]for j,z in known.items()},missing)for i,b in enumerate(self.bands)])
