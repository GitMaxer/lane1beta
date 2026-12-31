"""Wave20C — monotone reserve leases, no rotation of admitted residual axes.

Still source-owner scoped: does not migrate across a new M generation.
Existing expanded geometry is authoritative when encodable. New directions
consume orthogonal unused capacity and never increase the existing reserve
bound. If a batch exceeds the reserved physical radius, fail closed.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from . import reserved_frame as reserve,expand_frame as growth
from .factor_frame import NAMES,features
from .authority import issue,current
from ..blue_wave18_ca3_source_gate.gate import require

@dataclass(frozen=True)
class Lease:
    previous:object
    expanded:object
    added_rank:int
    def digest(self):
        return sha256(json.dumps(dict(previous=self.previous.digest(),expanded=self.expanded.digest(),added_rank=self.added_rank),sort_keys=True).encode()).hexdigest()

def geometry(lease):return lease.expanded if isinstance(lease,Lease) else lease

def start(source,initial,queries,seed,*,bound=None):
    g=reserve.acquire(source,initial,queries,seed)
    if bound is None:return g
    require(type(bound)in (float,int)and np.isfinite(bound)and bound>=g.bound,'preallocated reserve radius too small')
    return issue(reserve.ExpandedReserve(g.initial,g.grown,float(bound),g.witnesses))

def extend(source,previous,queries,seed):
    prev=geometry(previous);initial=prev.initial;pin=initial.base.frame.source_pin
    require(current(previous,source,pin) and current(prev,source,pin),'current reserve lease')
    candidate=reserve.acquire(source,initial,queries,seed)
    old={g.name:g for g in prev.grown};spec=[]
    for g in candidate.grown:
        C=np.asarray(g.basis);b=old.get(g.name)
        if b is not None:
            B=np.asarray(b.basis);C=C-B@(B.T@C)
        U,s,_=np.linalg.svd(C,full_matrices=False);rank=int(np.sum(s>1e-8))
        if rank:spec.append((g.name,U[:,:rank]))
    E=np.concatenate([np.asarray(b.embedding)for b in initial.base.frame.blocks]+[np.asarray(initial.base.radii).T,np.asarray(initial.radial)[:,None]]+[np.asarray(g.embedding)for g in prev.grown],axis=1)
    total=sum(D.shape[1]for _,D in spec);require(E.shape[1]+total<=64,'reserve rank exhausted')
    new=dict(old)
    if total:
        A=np.random.default_rng(seed+567+E.shape[1]).normal(size=(64,total));A-=E@(E.T@A);Q=np.linalg.qr(A)[0];require(np.max(abs(E.T@Q))<1e-9,'new lease axes orthogonal')
        offset=0
        for name,D in spec:
            rank=D.shape[1];b=new.get(name);P=Q[:,offset:offset+rank];offset+=rank
            if b is not None:D=np.concatenate([np.asarray(b.basis),D],axis=1);P=np.concatenate([np.asarray(b.embedding),P],axis=1)
            new[name]=growth.Growth(name,tuple(map(tuple,D)),tuple(map(tuple,P)))
    # Deduplicate exact source witnesses, not observations with new pins.
    witness={k:set(v)for k,v in prev.witnesses}
    for k,v in candidate.witnesses:witness.setdefault(k,set()).update(v)
    W=tuple((k,tuple(sorted(v)))for k,v in sorted(witness.items()))
    # Exact repeated evidence is idempotent. Do not accumulate a recursive
    # chain of no-op leases or churn the generation digest.
    require(current(previous,source,pin),'source changed during lease compilation')
    if total==0 and W==prev.witnesses:return previous
    updated=issue(reserve.ExpandedReserve(initial,tuple(new[n]for n in NAMES if n in new),prev.bound,W))
    # Validate the batch at frozen radius before publication. No new knowledge
    # is admitted by silently re-normalizing old accepted entries.
    for key,_ in W:
        status,z=reserve.encode(source,updated,key);require(status=='encoded' and z is not None,'new witness exceeds existing reserved radius')
        true=dict(zip(NAMES,features(source,key),strict=True));back=reserve.inverse(source,updated,z)
        require(max(float(np.max(abs(back[n]-true[n])))for n in back)<1e-8,'new lease inverse')
    require(current(previous,source,pin) and current(updated,source,pin),'source changed before lease issue')
    return issue(Lease(previous,updated,total))

def encode(source,lease,visible):
    if not isinstance(lease,Lease):return reserve.encode(source,lease,visible)
    g=lease.expanded;require(current(lease,source,g.initial.base.frame.source_pin),'current authenticated lease')
    # Old encodable vectors stay byte-exact even if concatenated new axes
    # cause a floating-point summation-order change.
    status,z=encode(source,lease.previous,visible)
    if z is not None:return status,z
    return reserve.encode(source,g,visible)

def inverse(source,lease,vector):
    g=geometry(lease);require(current(lease,source,g.initial.base.frame.source_pin),'current authenticated lease')
    return reserve.inverse(source,g,vector)
