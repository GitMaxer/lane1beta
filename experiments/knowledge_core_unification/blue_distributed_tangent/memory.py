"""Centered, address-bound simplex memory, with immutable evidence generations.

The known mask determines which facets exist; their two independent orientation
coordinates and one level coordinate are genuinely distributed across the
shared page. No per-address values or output IDs are stored in the directory.
Reuses HKB's address bindings. Unlike the erasure-only tangent solver, this
stores the centered 3-DOF representation directly and admits pages using that
rank. This is equivalent-information coding, not new semantic capacity.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np

from ..hkb.contract import encode, name, require
from ..hkb.joint import factual
from ..hkb.superposition import Slot, basis, _probe, values, _field, LIMIT, TOL

# Exact same affine plane as the Wave14 erasure reference; no hidden learned data.
_T = np.array([[1., 1., 0.], [-1., 1., 0.], [0., -2., 0.], [0., 0., 1.]]) / np.sqrt([2., 6., 1.])
_CENTER = np.array([1/3, 1/3, 1/3, 0.])
_T = np.frombuffer(_T.tobytes(), dtype=np.float64).reshape(4, 3)
_CENTER = np.frombuffer(_CENTER.tobytes(), dtype=np.float64)

def free(field):
    return ((values(field).reshape(-1,4)-_CENTER) @ _T).ravel()

def agrees_with_witness(field,observed):
    # Separate evidence lane verifies the recovered state; do not substitute
    # the observed value even when an otherwise valid page was rehashed.
    return (len(field.rows)==len(observed.rows) and all(
        a[:2]==b[:2] and np.allclose(a[2],b[2],rtol=0.0,atol=TOL)
        for a,b in zip(field.rows,observed.rows,strict=True)))

def design(slots, width, seed):
    return np.column_stack([
        (s.columns(width,seed).reshape(width,-1,4) @ _T).reshape(width,-1)
        for s in slots
    ])

def _layout(slots):
    return tuple((s.key,s.mask) for s in slots)

def _fields(slots, x):
    if not np.isfinite(x).all():
        return None
    result={}
    offset=0
    for s in slots:
        end=offset+3*s.mask.bit_count()
        f=_field(s,(x[offset:end].reshape(-1,3) @ _T.T + _CENTER).ravel())
        if f is None:return None
        result[s.key]=f
        offset=end
    return result if offset==len(x) else None

def _solve(a, v):
    if not np.isfinite(v).all() or a.shape[1]>len(v):
        return None
    x,_,rank,s=np.linalg.lstsq(a,v,rcond=1e-12)
    if rank!=a.shape[1] or s[-1]<=0 or s[0]>LIMIT*s[-1] or np.max(np.abs(a@x-v))>TOL:
        return None
    return x

@dataclass(frozen=True)
class TangentPage:
    slots: tuple
    signal: bytes

    @property
    def vector(self):
        return np.frombuffer(self.signal,dtype="<f8")

    def decode(self, seed):
        a=design(self.slots,len(self.vector),seed)
        x=_solve(a,self.vector)
        return None if x is None else _fields(self.slots,x)

def _build(items, width, seed, old):
    """Match HKB 75% independent-DOF reserve. Deterministic split on failure."""
    slots=tuple(s for s,_ in items)
    n=sum(s.mask.bit_count()*3 for s in slots)
    if n>width*3//4 and len(slots)>1:
        cut=len(slots)//2
    else:
        a=design(slots,width,seed)
        x=np.concatenate([free(f) for _,f in items])
        predecessor=old.get(_layout(slots))
        # Verify old page values from its signal, not from an unbound value cache.
        if predecessor is not None and predecessor.slots==slots:
            return [(predecessor,"unchanged",0)]
        fresh=None
        outcome="rebuilt";changed=len(slots)
        if predecessor is not None:
            prior=_solve(a,predecessor.vector)
            if prior is not None:
                # The actual old distributed state supplies the old coefficients.
                # Apply only changed address blocks, never cache field values.
                pieces=[];left=0
                for new,old_slot,(_,f) in zip(slots,predecessor.slots,items,strict=True):
                    right=left+3*new.mask.bit_count()
                    if new.proof!=old_slot.proof:
                        d=x[left:right]-prior[left:right]
                        if np.max(np.abs(d))>1e-12:
                            pieces.append((left,right,d))
                    left=right
                candidate=predecessor.vector.copy()
                for left,right,d in pieces:
                    candidate+=a[:,left:right] @ d
                # Check all decoded values after the local update, including
                # untouched addresses. Fall back to a clean rebuild on failure.
                check=_solve(a,candidate)
                if check is not None:
                    check_rows=_fields(slots,check)
                    if check_rows is not None and all(np.max(np.abs(values(check_rows[s.key])-values(f)))<TOL for s,f in items):
                        fresh=candidate
                        changed=len(pieces)
                        outcome="local_delta"
        if fresh is None:
            fresh=a@x
        recovered=check if outcome=="local_delta" else _solve(a,fresh)
        rows=None if recovered is None else _fields(slots,recovered)
        if rows is not None and all(np.max(np.abs(values(rows[s.key])-values(f)))<TOL for s,f in items):
            return [(TangentPage(slots,fresh.astype("<f8").tobytes()),outcome,changed)]
        require(len(slots)>1,"could not recover single tangent field")
        cut=len(slots)//2
    return _build(items[:cut],width,seed,old)+_build(items[cut:],width,seed,old)

def _pack(items,width,seed,old):
    # Deterministic append packing; oversized single address is kept intact.
    chunk=[];size=0;out=[]
    for item in items:
        count=3*item[0].mask.bit_count()
        if chunk and size+count>width*3//4:
            out.extend(_build(chunk,width,seed,old));chunk=[];size=0
        chunk.append(item);size+=count
    if chunk:out.extend(_build(chunk,width,seed,old))
    return out

def _directory(body,predicates,width,seed,pages):
    return encode(["hkb.tangent-memory.v1",body._owner.namespace,predicates,width,seed,
                   [[(s.key,hex(s.mask),s.proof) for s in p.slots] for p in pages]])

def _digest(body,predicates,width,seed,pages):
    h=sha256(_directory(body,predicates,width,seed,pages))
    for page in pages:h.update(page.signal)
    return h.hexdigest()

@dataclass(frozen=True)
class TangentMemory:
    owner: object
    predicates: tuple
    width: int
    seed: int
    epoch: int
    pages: tuple
    generation: str
    updates: tuple=()
    _binding:tuple=field(default=(),repr=False,compare=False)
    _validated_generation:str=field(default="",init=False,repr=False,compare=False)

    @classmethod
    def acquire(cls, body, predicates, *, width=256, seed=9413):
        basis(width)
        require(type(seed)is int and 0<=seed<2**32,"binding seed")
        require(type(predicates)is tuple and 0<len(predicates)<=32
                and all(name(p) in body.roles for p in predicates)
                and len(set(predicates))==len(predicates),"memory predicates")
        return cls(body,tuple(sorted(predicates)),width,seed,-1,(), "",(),(body._owner,body._atlas)).refresh()

    def _same_owner(self):
        return len(self._binding)==2 and self.owner._owner is self._binding[0] and self.owner._atlas is self._binding[1]
    def current(self):
        if not self._same_owner():return False
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch

    def content_current(self):
        return self._same_owner() and self.generation==_digest(self.owner,self.predicates,self.width,self.seed,self.pages)

    def refresh(self):
        require(self._same_owner(),"owner replaced")
        trusted=self.content_current() and self._validated_generation==self.generation
        if self.current() and trusted:return self
        b=self.owner;epoch=b._atlas.epoch;items=[]
        for prefix in sorted(b._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:continue
            left,right=b.roles[pred]
            key=prefix+(right if role==left else left,)
            f=factual(b,_probe(key))
            if f.paired.rows:items.append((Slot.from_facts(key,f),f.paired))
        old={_layout(p.slots):p for p in self.pages} if trusted else {}
        results=_pack(items,self.width,self.seed,old) if items else []
        pages=tuple(p for p,_,_ in results)
        h=_digest(b,self.predicates,self.width,self.seed,pages)
        require(b._atlas.epoch==epoch,"concurrent modification")
        result=TangentMemory(b,self.predicates,self.width,self.seed,epoch,pages,h,
                             tuple((kind,changed,len(p.slots)) for p,kind,changed in results),self._binding)
        object.__setattr__(result,"_validated_generation",h)
        return result

    def recover(self,key):
        if not self.current():return "stale",None
        if not self.content_current():return "interference",None
        for p in self.pages:
            if key in (s.key for s in p.slots):
                result=p.decode(self.seed)
                if not self.current():return "stale",None
                return ("recovered",result[key]) if result is not None else ("interference",None)
        return "missing",None

    def allocation(self):
        return {"pages":len(self.pages),"slots":sum(len(p.slots) for p in self.pages),
                "payload":sum(len(p.signal) for p in self.pages),
                "directory":len(_directory(self.owner,self.predicates,self.width,self.seed,self.pages)),
                "generation_and_epoch":len(self.generation)+8}
