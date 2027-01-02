"""Finite two-speed receptor memory.

A sealed subspace contains witnessed role features, not token identities,
target labels, HKB contents or native synaptic matrices. Compression preserves
the *action* on that subspace, rather than preserving parameter coordinates.
All mutations are proposals; physical admission is kept outside this module.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,json
import numpy as np
from receptor import Receiver,DIM,MAX_RANK
from geometry import unit

VERSION="agn9-metabolic-receptor-v1"
WITNESS_CAP=32
TOL=1e-9

def matrix(block):
    return block.left@block.right.T

def frob(x):
    return float(np.linalg.norm(x))

def _factors(m,rank):
    u,s,v=np.linalg.svd(m,full_matrices=False)
    k=min(rank,int(np.count_nonzero(s>1e-12*max(float(s[0]),1.))))
    return u[:,:k]*s[:k],v[:k].T

@dataclass(frozen=True)
class Witness:
    basis:np.ndarray
    def __post_init__(self):
        q=np.array(self.basis,dtype=float,copy=True)
        if q.ndim!=2 or q.shape[0]!=DIM or q.shape[1]>WITNESS_CAP or not np.isfinite(q).all():
            raise ValueError("witness rank bound")
        if frob(q.T@q-np.eye(q.shape[1]))>TOL:raise ValueError("witness orthogonality")
        q.flags.writeable=False;object.__setattr__(self,"basis",q)
    @classmethod
    def empty(cls):return cls(np.empty((DIM,0)))
    @property
    def rank(self):return self.basis.shape[1]
    @property
    def nbytes(self):return self.basis.nbytes
    def extend(self,features):
        f=np.asarray(features,dtype=float).reshape(-1,DIM)
        if not np.isfinite(f).all() or np.any(np.linalg.norm(f,axis=1)>1.+TOL):
            raise ValueError("witness must be normalized role feature")
        if not len(f):return self,True,0.
        q=self.basis;res=f.T-q@(q.T@f.T)
        u,s,_=np.linalg.svd(res,full_matrices=False)
        k=int(np.count_nonzero(s>1e-10*max(1.,float(s[0]))))
        if self.rank+k>WITNESS_CAP:return self,False,float(frob(res))
        # Reorthogonalize only the new directions; old sealed basis remains exact.
        new=u[:,:k]-q@(q.T@u[:,:k])
        if k:new=np.linalg.qr(new,mode="reduced")[0]
        out=Witness(np.concatenate([q,new],axis=1))
        err=float(np.max(np.linalg.norm(f.T-out.basis@(out.basis.T@f.T),axis=0)))
        if err>TOL:raise RuntimeError("unsealed feature")
        return out,True,err

@dataclass(frozen=True)
class Memory:
    stable:Receiver
    witness:Witness
    generation:int=0
    def __post_init__(self):
        if not isinstance(self.stable,Receiver) or not isinstance(self.witness,Witness) or type(self.generation) is not int or self.generation<0:
            raise ValueError("memory ABI")
    @classmethod
    def empty(cls,n):return cls(Receiver.zero(n),Witness.empty())
    def state(self):
        return dict(version=VERSION,generation=self.generation,stable=self.stable.state(),witness=self.witness.basis.tolist())
    @classmethod
    def from_state(cls,d):
        if not isinstance(d,dict) or set(d)!={"version","generation","stable","witness"} or d["version"]!=VERSION:
            raise ValueError("memory schema")
        return cls(Receiver.from_state(d["stable"]),Witness(d["witness"]),d["generation"])
    def digest(self):
        return hashlib.sha256(json.dumps(self.state(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    @property
    def nbytes(self):return self.stable.nbytes+self.witness.nbytes
    def promote(self,candidate,witness,admitted):
        if not admitted:return self
        if not isinstance(candidate,Receiver) or candidate.n!=self.stable.n or not isinstance(witness,Witness):
            raise ValueError("candidate ABI")
        q=self.witness.basis
        if frob(q-witness.basis@(witness.basis.T@q))>TOL or frob((matrix(candidate)-matrix(self.stable))@q)>TOL:
            raise ValueError("destructive consolidation")
        return Memory(candidate,witness,self.generation+1)

@dataclass(frozen=True)
class FastReceiver:
    """Transient factors for the uncompressed control (at most rank six)."""
    left:np.ndarray
    right:np.ndarray
    def __post_init__(self):
        a=np.array(self.left,float,copy=True);b=np.array(self.right,float,copy=True)
        if a.ndim!=2 or a.shape[0]<2 or a.shape[1]>MAX_RANK+2 or b.shape!=(DIM,a.shape[1]) or not np.isfinite(a).all() or not np.isfinite(b).all() or frob(a@b.T)>2.+1e-10:
            raise ValueError("transient rank/norm bound")
        a.flags.writeable=False;b.flags.writeable=False
        object.__setattr__(self,"left",a);object.__setattr__(self,"right",b)
    @property
    def n(self):return self.left.shape[0]
    @property
    def rank(self):return self.left.shape[1]
    @property
    def norm(self):return frob(matrix(self))
    @property
    def nbytes(self):return self.left.nbytes+self.right.nbytes
    def respond(self,f):
        f=np.asarray(f,float)
        if f.shape!=(DIM,) or not np.isfinite(f).all() or frob(f)>1.+TOL:raise ValueError("role feature")
        return self.left@(self.right.T@f)

def metabolic_budget(readiness):
    # Only measured AGN8 ATP*(1-Ado)*DA gate enters this operator.
    # Low readiness admits one provisional rank and no growth at zero.
    if not np.isfinite(readiness) or not 0<=readiness<=1:raise ValueError("chemical readiness")
    return dict(rank=0 if readiness<=0 else (1 if readiness<.25 else 2),
                trust=.80*min(1.,readiness/.25),norm_cap=1.2+.8*readiness)

def constrained_compress(target,witness,rank=MAX_RANK):
    m=np.asarray(target,float);q=witness.basis
    if m.ndim!=2 or m.shape[1]!=DIM or not np.isfinite(m).all() or not 1<=rank<=MAX_RANK:
        raise ValueError("compression ABI")
    # Keep the entire output image of the protected input subspace.
    # Within its orthogonal complement choose the optimal leading directions.
    protected=m@q
    if q.shape[1]:
        a,s,_=np.linalg.svd(protected,full_matrices=False)
        k=int(np.count_nonzero(s>1e-12*max(1.,float(s[0]))))
        fixed=a[:,:k]
    else:k=0;fixed=np.empty((m.shape[0],0))
    if k>rank:raise ValueError("sealed image exceeds rank budget")
    residual=m-fixed@(fixed.T@m)
    u,s,_=np.linalg.svd(residual,full_matrices=False)
    r=min(rank-k,int(np.count_nonzero(s>1e-12*max(1.,float(s[0])))))
    new=u[:,:r]-fixed@(fixed.T@u[:,:r])
    if r:new=np.linalg.qr(new,mode="reduced")[0]
    out=np.concatenate([fixed,new],axis=1)
    c=Receiver(out,m.T@out)
    loss=frob(m-matrix(c));err=frob((matrix(c)-m)@q)
    if err>TOL:raise RuntimeError("protected compression error")
    return c,dict(protected_image_rank=k,compression_loss=loss,compression_protected_error=err)

def propose(memory,delta,readiness):
    """Protect the sealed image; reserve energy by attenuating only the
    unsealed complement. Never decay the stable state without admission.
    """
    s=matrix(memory.stable);q=memory.witness.basis;b=metabolic_budget(readiness)
    if delta.n!=memory.stable.n or delta.rank>2:raise ValueError("fast delta")
    if delta.rank==0 or b["rank"]==0 or delta.norm<=1e-12:
        return memory.stable,memory.stable,memory.stable,dict(changed=False,reason="no-qualified-event",**b)
    d=matrix(delta);d=d-(d@q)@q.T
    # Rank and norm limit apply even to a caller-supplied proposal.
    a,v=_factors(d,b["rank"]);d=a@v.T
    d*=min(1.,b["trust"]/max(frob(d),1e-30))
    if frob(d)<=1e-12:return memory.stable,memory.stable,memory.stable,dict(changed=False,reason="protected-saturation",**b)
    locked=(s@q)@q.T
    free=s-locked+d
    # The locked image is non-negotiable even if a low metabolic cap is below it.
    cap=max(frob(locked),b["norm_cap"])
    room=np.sqrt(max(0.,cap**2-frob(locked)**2))
    fast_scale=min(1.,room/max(frob(free),1e-30))
    target=locked+fast_scale*free
    if frob(target-s)<=1e-12:
        return memory.stable,memory.stable,memory.stable,dict(changed=False,reason="no-free-budget",**b)
    a,v=_factors(target,MAX_RANK+2);fast=FastReceiver(a,v)
    if frob(matrix(fast)-target)>TOL:raise RuntimeError("transient factorization loss")
    compact,p=constrained_compress(target,memory.witness)
    a,v=_factors(target,MAX_RANK);naive=Receiver(a,v)
    err=frob((matrix(compact)-s)@q)
    if err>TOL:raise RuntimeError("old receptor action changed")
    return fast,compact,naive,dict(changed=frob(matrix(compact)-s)>1e-12,reason="proposal",
        fast_rank=fast.rank,compact_rank=compact.rank,naive_rank=naive.rank,fast_norm=fast.norm,
        compact_norm=compact.norm,naive_norm=naive.norm,free_scale=float(fast_scale),protected_error=err,
        naive_protected_error=frob((matrix(naive)-s)@q),update_norm=frob(matrix(compact)-s),**p,**b)
