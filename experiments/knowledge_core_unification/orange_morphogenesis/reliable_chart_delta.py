"""Low-rank principal-plane chart correction, shared immutable base.
Stores only changed orthogonal planes, not a second dense projector.
No knowledge-source admission; numeric chart deltas must be qualified
by the owning source model before use.
"""
from dataclasses import dataclass
import numpy as np
from hashlib import sha256

def _basis(U):
    z=np.asarray(U,dtype=np.float64)
    if z.ndim!=2 or z.shape[1]<1 or z.shape[0]<z.shape[1] or not np.isfinite(z).all() or np.max(abs(z.T@z-np.eye(z.shape[1])))>1e-8:raise ValueError('orthonormal source chart required')
    return z

def _pin(U):
    return sha256(np.asarray(U,dtype="<f8",order="C").tobytes()+str(U.shape).encode()).hexdigest()

@dataclass(frozen=True)
class ChartDelta:
    a: np.ndarray
    w: np.ndarray
    c: np.ndarray
    s: np.ndarray
    base_pin: str
    def __post_init__(self):
        # Bytes-backed arrays cannot be made writable by the caller.
        for key in ('a','w','c','s'):
            z=np.asarray(getattr(self,key),dtype=np.float64,order='C')
            object.__setattr__(self,key,np.frombuffer(z.tobytes(),dtype=np.float64).reshape(z.shape))
        if type(self.base_pin)is not str or len(self.base_pin)!=64 or any(c not in "0123456789abcdef" for c in self.base_pin):raise ValueError("base chart content pin")
        k=len(self.c)
        if self.a.ndim!=2 or self.w.ndim!=2 or self.a.shape[1]!=k or self.w.shape[1]!=k or self.s.shape!=(k,) or self.c.shape!=(k,) or not all(np.isfinite(z).all() for z in (self.a,self.w,self.c,self.s)):raise ValueError('finite chart planes')
        if k and (np.max(abs(self.a.T@self.a-np.eye(k)))>1e-7 or np.max(abs(self.w.T@self.w-np.eye(k)))>1e-7 or np.max(abs(self.c*self.c+self.s*self.s-1))>1e-8):raise ValueError('orthogonal chart planes')
    @property
    def rank(self):return len(self.c)
    @property
    def coordinates(self):return self.a.size+self.w.size+self.c.size+self.s.size
    def select(self,indices):
        i=np.asarray(indices,dtype=int)
        if i.ndim!=1 or len(np.unique(i))!=len(i) or np.any(i<0) or np.any(i>=self.rank):raise ValueError('unique chart planes')
        return ChartDelta(self.a[:,i],self.w[:,i],self.c[i],self.s[i],self.base_pin)
    def pair(self,base):
        U=_basis(base)
        if _pin(U)!=self.base_pin or U.shape!=(self.w.shape[0],self.a.shape[0]) or (self.rank and np.max(abs(U.T@self.w))>1e-7):raise ValueError('different base geometry')
        old=U@self.a;new=old*self.c+self.w*self.s
        return old,new
    def project(self,x,base):
        U=_basis(base);z=np.asarray(x,dtype=np.float64)
        if z.ndim<1 or z.shape[-1]!=U.shape[0] or not np.isfinite(z).all():raise ValueError('finite chart cue')
        a,b=self.pair(U)
        return (z@U)@U.T+(z@b)@b.T-(z@a)@a.T

def principal_delta(base,local,tolerance=1e-7):
    U=_basis(base);V=_basis(local)
    if U.shape!=V.shape or not 1e-10<=tolerance<=1e-3:raise ValueError('same chart dimensions and bounded tolerance')
    L,c,Rt=np.linalg.svd(U.T@V,full_matrices=False)
    old=U@L;new=V@Rt.T;c=np.clip(c,0.,1.)
    # Residual directly gives sin, avoiding cancellation when cos≈1.
    normal=new-old*c;s=np.linalg.norm(normal,axis=0);keep=s>tolerance
    c=c[keep];s=s[keep];norm=np.sqrt(c*c+s*s)
    return ChartDelta(L[:,keep],normal[:,keep]/s,c/norm,s/norm,_pin(U))
