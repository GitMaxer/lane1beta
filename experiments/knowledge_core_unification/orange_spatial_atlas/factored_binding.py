"""Fixed-width independent local role fields + shared conjunctive phase band.

Each witnessed triple contributes a fixed L2-one C. Sum is linear over
observations; bound plane multiplication is invertible given two roles.
Local factors are separately addressable; changing role j affects its own
factor and shared association, not the other factors. No source authority.
"""
from dataclasses import dataclass
import numpy as np
from .role_binding import RoleBinding

@dataclass(frozen=True)
class FactoredBinding:
    widths: tuple
    local: tuple
    bound: tuple

    def __post_init__(self):
        w=self.widths
        if type(w)is not tuple or len(w)!=4 or any(type(x)is not int or x<0 or x%2 for x in w) or sum(w)!=64:raise ValueError("64 real coordinates/even factors")
        for group,expected in ((self.local,w[:3]),(self.bound,(w[3],)*3)):
            if type(group)is not tuple or len(group)!=3:raise ValueError("three explicit role maps")
            for p,n in zip(group,expected):
                if type(p)is not tuple or len(p)!=n//2 or any(type(i)is not int or not 0<=i<32 for i in p) or len(set(p))!=len(p):raise ValueError("unique canonical phase planes")

    @classmethod
    def seeded(cls,seed,widths):
        if type(widths)is not tuple or len(widths)!=4 or any(type(x)is not int or x<0 or x%2 for x in widths) or sum(widths)!=64:raise ValueError("64 real coordinates/even factors")
        rng=np.random.default_rng(seed);local=tuple(tuple(map(int,rng.permutation(32)[:n//2]))for n in widths[:3])
        bound=tuple(tuple(map(int,rng.permutation(32)[:widths[3]//2]))for _ in range(3))
        return cls(widths,local,bound)
    @property
    def plane_bytes(self):return 8*(sum(map(len,self.local))+sum(map(len,self.bound)))
    def _z(self,z):
        z=np.asarray(z,dtype=complex)
        if z.shape[-1:]!=(32,) or not np.isfinite(z).all()or np.any(abs(abs(z)-1)>1e-10):raise ValueError("canonical unit phases")
        return z
    def encode(self,triples):
        z=self._z(triples)
        if z.shape[-2:]!=(3,32):raise ValueError("role triples")
        local=[z[...,k,list(p)]/np.sqrt(32) for k,p in enumerate(self.local)]
        # Unit pair amplitudes, fixed norm mass by width.
        bound=np.prod(np.stack([z[...,k,list(p)]for k,p in enumerate(self.bound)],axis=0),axis=0)/np.sqrt(32)
        return RoleBinding.real(np.concatenate(local+[bound],axis=-1))
    def bundle(self,triples):
        c=self.encode(triples)
        if c.ndim!=2 or len(c)==0:raise ValueError("one bank of observed triples")
        return c.sum(0)
    def read_features(self,c,known,missing):
        if type(missing)is not int or missing not in (0,1,2) or type(known)is not dict or set(known)!={0,1,2}-{missing}:raise ValueError("two observed known roles")
        c=np.asarray(c,dtype=float)
        if c.shape[-1:]!=(64,)or not np.isfinite(c).all():raise ValueError("finite C64")
        p=c[...,::2]+1j*c[...,1::2]
        n=sum(self.widths[:missing])//2;m=self.widths[missing]//2;off=sum(self.widths[:3])//2
        v=p[...,n:n+m];b=p[...,off:].copy()
        for k in sorted(known):
            z=self._z(known[k])
            if z.shape[:-1]!=c.shape[:-1]:raise ValueError("role cues match exact bank batch")
            b*=np.conj(z[...,list(self.bound[k])])
        return v,b
    def score_query(self,c,known,missing):
        """Sparse unscattering into original 32 source-phase coordinates.
        Dot with source phase is exact candidate-dependent C inner product,
        not an answer selection. No whole-vector normalization required.
        """
        local,bound=self.read_features(c,known,missing)
        out=np.zeros(local.shape[:-1]+(32,),complex)
        out[...,list(self.local[missing])]+=local/np.sqrt(32)
        out[...,list(self.bound[missing])]+=bound/np.sqrt(32)
        return RoleBinding.real(out)
    def inverse_features(self,c,known,missing):
        """A separate learned readout receives a 64-real feature vector.
        Preserve all local factors (including others) plus conjugated
        binding plane. Learned model is not a chart dependency.
        """
        local,bound=self.read_features(c,known,missing)
        return np.concatenate((np.asarray(c)[...,:sum(self.widths[:3])],RoleBinding.real(bound)),axis=-1)
