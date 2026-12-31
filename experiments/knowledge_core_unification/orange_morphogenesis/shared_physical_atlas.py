"""M122 fixed, lossless shared physical spectral atlas.

Fit only the predeclared initial-wave physical source FIT predictions.
Uncentered SVD defines a common orthonormal basis; the prefix retains
shared physical geometry, only the complementary coordinates are
source-context bound by signed permutation. No future samples/held
are used in fit; namespace fixes context permutation.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np

@dataclass(frozen=True)
class SharedPhysicalAtlas:
    basis:np.ndarray
    shared_rank:int
    namespace:int
    fit_energy:float
    def _coords(self,key):
        n=self.basis.shape[1]-self.shared_rank
        g=np.random.default_rng(int.from_bytes(sha256(f'{self.namespace}:atlas:{key}'.encode()).digest()[:8],'little'))
        return g.permutation(n),g.choice((-1.,1.),size=n)
    def encode(self,x,key=None):
        a=np.asarray(x,float)
        if a.shape!=(self.basis.shape[1],) or not np.isfinite(a).all():raise ValueError('finite qualified physical field')
        z=self.basis@a
        if key is not None:
            p,s=self._coords(key);z[self.shared_rank:]=z[self.shared_rank:][p]*s
        return z
    def inverse(self,z,key=None):
        a=np.asarray(z,float).copy()
        if a.shape!=(self.basis.shape[1],) or not np.isfinite(a).all():raise ValueError('finite atlas field')
        if key is not None:
            p,s=self._coords(key);z=np.empty_like(a[self.shared_rank:]);z[p]=a[self.shared_rank:]*s;a[self.shared_rank:]=z
        return self.basis.T@a
    def distributed(self,x,key=None):
        """Conjugate complementary isometry back into distributed original
        physical coordinates; shared space stays distributed across mask."""
        return self.basis.T@self.encode(x,key)
    def inverse_distributed(self,x,key=None):
        a=np.asarray(x,float)
        if a.shape!=(self.basis.shape[1],) or not np.isfinite(a).all():raise ValueError('finite distributed atlas field')
        return self.inverse(self.basis@a,key)

def fit_atlas(first_wave_source_fields,namespace,*,energy=.95):
    x=np.asarray(first_wave_source_fields,float)
    if x.ndim!=2 or len(x)<2 or x.shape[1]<2 or not np.isfinite(x).all() or not 0<energy<=1 or type(namespace)is not int:raise ValueError('finite initial-wave source FIT')
    _,s,q=np.linalg.svd(x,full_matrices=True)
    total=float(s@s)
    if total<=1e-20:raise ValueError('nonzero physical fit')
    rank=min(x.shape[1],int(np.searchsorted(np.cumsum(s*s),energy*total))+1)
    q=q.copy();q.setflags(write=False)
    return SharedPhysicalAtlas(q,rank,namespace,float(np.sum(s[:rank]**2)/total))
