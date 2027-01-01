"""Optional TT carrier for source-attested tensors; not a new factual authority.

A dense transient small tile is consolidated with Oseledets TT-SVD, exact
source directory remains separate, and local edits use copy-on-write overlays.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from math import prod

TOL=1e-8
MAX_TILE_ELEMENTS=1<<18

def seal(cores, entries, overlay, shape, epoch, bound):
    h=sha256(json.dumps([shape, epoch, bound, sorted(entries.items()), sorted(overlay.items())],
                        separators=(",", ":"), allow_nan=False).encode())
    for core in cores:
        h.update(str(core.shape).encode())
        h.update(core.astype("<f8",copy=False).tobytes())
    return h.hexdigest()

def tt_svd(tensor, rank_cap, eps):
    """Truncate each unfolding; reject instead of silently exceeding error."""
    a=np.asarray(tensor,dtype=np.float64)
    if a.ndim<2 or a.size>MAX_TILE_ELEMENTS or not np.isfinite(a).all():
        raise ValueError("invalid or oversized tile")
    if type(rank_cap) is not int or rank_cap<1 or eps<0 or not np.isfinite(eps):
        raise ValueError("invalid rank/tolerance")
    delta=eps*np.linalg.norm(a)/np.sqrt(a.ndim-1)
    cores=[]; rank=1; unfold=a; tail=0.
    for n in a.shape[:-1]:
        u,s,v=np.linalg.svd(unfold.reshape(rank*n,-1),full_matrices=False)
        r=next((k for k in range(1,len(s)+1) if np.linalg.norm(s[k:])<=delta),len(s))
        r=min(r,rank_cap)
        tail+=float(np.sum(s[r:]**2))
        cores.append(u[:,:r].reshape(rank,n,r))
        unfold=s[:r,None]*v[:r]; rank=r
    cores.append(unfold.reshape(rank,a.shape[-1],1))
    return tuple(np.frombuffer(np.ascontiguousarray(c,dtype="<f8").tobytes(),
                               dtype="<f8").reshape(c.shape) for c in cores), tail**.5

def value_at(cores, key):
    x=np.ones(1)
    for i,c in zip(key,cores[:-1],strict=True):
        x=x@c[:,i,:]
    return (x@cores[-1][:,:,0]).tolist()

def field_valid(v):
    return (len(v)==4 and bool(np.isfinite(v).all()) and
            min(v[:3])>=-TOL and abs(sum(v[:3])-1)<TOL and
            -TOL<=v[3]<=1+TOL and abs(63*v[3]-round(63*v[3]))<TOL)

def equivalent(a,b):
    return field_valid(a) and field_valid(b) and max(abs(x-y) for x,y in zip(a,b,strict=True))<TOL

@dataclass(frozen=True)
class Snapshot:
    shape:tuple
    cores:tuple
    entries:tuple
    overlay:tuple
    generation:str
    epoch:int
    error_bound:float

    @staticmethod
    def build(shape, records, rank_cap=8, byte_cap=1<<17, eps=1e-12, epoch=0):
        """records[key]=(source pin, tuple of four HKB-like coefficients).
        Admission verifies every observed value, not just Frobenius residual."""
        if len(shape)<2 or shape[-1]!=4 or prod(shape)>MAX_TILE_ELEMENTS:
            raise ValueError("unsupported tile")
        dense=np.zeros(shape)
        entries={}
        for key,(pin,v) in records.items():
            if len(key)!=len(shape)-1 or any(type(i) is not int or i<0 or i>=n for i,n in zip(key,shape)):
                raise ValueError("key")
            if not isinstance(pin,str) or not pin or not field_valid(v):
                raise ValueError("source/value")
            dense[key]=v; entries[key]=pin
        cores,bound=tt_svd(dense,rank_cap,eps)
        if sum(c.nbytes for c in cores)>byte_cap:
            return None
        if any(not equivalent(value_at(cores,k),v) for k,(p,v) in records.items()):
            return None
        overlay={}
        return Snapshot(tuple(shape), cores,tuple(sorted(entries.items())),(),
                        seal(cores,entries,overlay,tuple(shape),epoch,bound),epoch,bound)

    def valid(self):
        try:
            return self.generation==seal(self.cores,dict(self.entries),dict(self.overlay),self.shape,self.epoch,self.error_bound)
        except (TypeError, ValueError, AttributeError, OverflowError):
            return False

    def consolidate(self, authoritative_records, current_epoch, *, rank_cap=8, byte_cap=1<<17):
        """Rebuild only from a complete, current receipt set. Refuse missing/foreign facts."""
        if not self.valid() or current_epoch!=self.epoch:
            raise ValueError("stale or corrupt")
        live=dict(self.entries)
        for key,(pin,v) in self.overlay:
            if v is None:
                live.pop(key,None)
            else:
                live[key]=pin
        if set(live)!=set(authoritative_records):
            raise ValueError("source coverage")
        inputs=tuple(authoritative_records.items())
        reads=self.read_many(((key,p) for key,(p,v) in inputs),current_epoch)
        if any(status!="observed" or not equivalent(recovered,actual)
               for (status,recovered),(_,(_,actual)) in zip(reads,inputs,strict=True)):
            raise ValueError("source mismatch")
        return Snapshot.build(self.shape,authoritative_records,rank_cap,byte_cap,epoch=current_epoch)

    def read_many(self, requests, current_epoch):
        req=tuple(requests)
        if current_epoch!=self.epoch: return tuple(("stale",None) for _ in req)
        if not self.valid(): return tuple(("interference",None) for _ in req)
        entry=dict(self.entries); updates=dict(self.overlay)
        return tuple(self._read(k,p,entry,updates) for k,p in req)

    def read(self,key,current_pin,current_epoch):
        return self.read_many(((key,current_pin),),current_epoch)[0]

    def _read(self,key,current_pin,entry,updates):
        if key in updates:
            pin,value=updates[key]
            if value is None: return "revoked",None
        elif key in entry:
            pin,value=entry[key],value_at(self.cores,key)
        else:
            return "unknown",None
        if not current_pin or pin!=current_pin: return "unattested",None
        if not field_valid(value): return "interference",None
        return "observed",tuple(value)

    def update(self,key,new_pin,value,*,old_pin,current_epoch,next_epoch):
        """Caller is a trusted external source-authority adapter; no self-confirmation."""
        if not self.valid() or current_epoch!=self.epoch or next_epoch!=current_epoch+1:
            raise ValueError("stale or corrupt")
        if len(key)!=len(self.shape)-1 or any(type(i) is not int or i<0 or i>=n for i,n in zip(key,self.shape)):
            raise ValueError("key")
        previous=dict(self.entries); updates=dict(self.overlay)
        pin=updates[key][0] if key in updates else previous.get(key)
        if pin!=old_pin or not isinstance(new_pin,str) or not new_pin or new_pin==old_pin:
            raise ValueError("authority pin/corrected version")
        if value is not None and not field_valid(value): raise ValueError("value")
        updates[key]=(new_pin,None if value is None else tuple(float(v) for v in value))
        return Snapshot(self.shape,self.cores,self.entries,tuple(sorted(updates.items())),
                        seal(self.cores,previous,updates,self.shape,next_epoch,self.error_bound),next_epoch,self.error_bound)

    def sizes(self):
        return {"cores":sum(c.nbytes for c in self.cores),
                "directory":len(json.dumps(self.entries,separators=(",",":")).encode()),
                "overlay":len(json.dumps(self.overlay,separators=(",",":")).encode()),
                "header":len(self.generation)+8}
