"""Experimental payload-only codecs with EXACT source-value verification.

Each method shares one identical support/receipt catalogue owned by the
tiered carrier. Codec outputs are not factual authority.
"""
from dataclasses import dataclass
from math import prod
import numpy as np
from ..purple_tt_consolidation_20270101.carrier import tt_svd,value_at,equivalent

MAX_TILE_ELEMENTS=1<<18

def immutable(a):
    a=np.asarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)

def cp_reconstruct(factors):
    out=factors[0]
    for f in factors[1:]:
        out=np.einsum("...r,jr->...jr",out,f)
    return out.sum(axis=-1)

def khatri(factors):
    x=factors[0]
    for f in factors[1:]:
        x=np.einsum("ir,jr->ijr",x,f).reshape(-1,x.shape[-1])
    return x

def cp_als(a,rank,*,seed=0,steps=120):
    """Bounded CP-ALS via direct least squares rather than normal equations.

    This is an optimization candidate, not an optimal-rank oracle.
    """
    rng=np.random.default_rng(seed)
    norm=max(float(np.linalg.norm(a)),1e-12)
    fs=[rng.normal(size=(n,rank)) for n in a.shape]
    unfolds=[np.moveaxis(a,i,0).reshape(n,-1) for i,n in enumerate(a.shape)]
    previous=float("inf")
    for step in range(steps):
        for i in range(a.ndim):
            other=[f for j,f in enumerate(fs) if j!=i]
            design=khatri(other)
            f=np.linalg.lstsq(design,unfolds[i].T,rcond=1e-12)[0].T
            if not np.isfinite(f).all():return None
            fs[i]=f
        # redistribute scale to last factor; avoid degenerate cancellation
        for f in fs[:-1]:
            scale=np.linalg.norm(f,axis=0)
            scale=np.where(scale>1e-14,scale,1.)
            f/=scale
            fs[-1]*=scale
        if not np.isfinite(fs[-1]).all() or np.linalg.norm(fs[-1])>100*norm:return None
        err=float(np.linalg.norm(cp_reconstruct(fs)-a))
        if err<1e-9:return tuple(immutable(f) for f in fs)
        if abs(previous-err)<1e-13*norm:return None
        previous=err
    return None

@dataclass(frozen=True)
class Codec:
    kind:str
    arrays:tuple
    def read(self,key,index):
        if self.kind=="tt": return tuple(value_at(self.arrays,key))
        if self.kind=="cp":
            z=np.ones(self.arrays[0].shape[1])
            for i,f in zip(key,self.arrays[:-1],strict=True):z*=f[i]
            return tuple(self.arrays[-1]@z)
        if self.kind=="flat":
            a,b=self.arrays[0][index]
            return (a,b,1.-a-b,int(self.arrays[1][index])/63.)
        raise ValueError("codec")
    @property
    def nbytes(self): return sum(a.nbytes for a in self.arrays)

def candidates(shape,values,byte_cap,*,cp_steps=120,cp_seed=0,rank_cap=4,methods=("flat","tt","cp"),cp_prune=False):
    if prod(shape)>MAX_TILE_ELEMENTS or shape[-1]!=4:raise ValueError("tile")
    vals=tuple(sorted(values.items()))
    dense=np.zeros(shape)
    for k,v in vals:dense[k]=v
    raw=np.array([v for _,v in vals]).reshape(-1,4)
    levels=np.ascontiguousarray(np.rint(raw[:,3]*63),dtype="u1")
    flat=Codec("flat",(immutable(raw[:,:2]),np.frombuffer(levels.tobytes(),dtype="u1")))
    def guard(codec):
        return codec.nbytes<=byte_cap and all(equivalent(codec.read(k,i),v) for i,(k,v) in enumerate(vals))
    out={"flat":flat if guard(flat) else None,"tt":None,"cp":None}
    if "tt" in methods:
        cores,bound=tt_svd(dense,rank_cap,1e-12)
        tt=Codec("tt",cores)
        if guard(tt):out["tt"]=tt
    if "cp" in methods and len(vals):
        # A CP rank-R tensor has every matricization rank <=R. Since
        # this CP routine requires *dense* residual <1e-9 (including zeros),
        # Eckart-Young tail is a necessary bound, not an observed-only claim.
        spectra=[]
        if cp_prune:
            for cut in range(1,len(shape)):
                spectra.append(np.linalg.svd(dense.reshape(prod(shape[:cut]),-1),compute_uv=False))
        inc=min((v.nbytes for v in out.values() if v is not None),default=byte_cap+1)
        for rank in (1,2,4):
            if rank>rank_cap or sum(shape)*rank*8>byte_cap:continue
            if cp_prune and (sum(shape)*rank*8>=inc or
                    any(np.linalg.norm(sig[rank:])>1.01e-9 for sig in spectra)):
                continue
            for s in (cp_seed,cp_seed+1):
                fs=cp_als(dense,rank,seed=s,steps=cp_steps)
                if fs is not None:
                    cp=Codec("cp",fs)
                    if guard(cp):
                        out["cp"]=cp;break
            if out["cp"] is not None:break
    return out
