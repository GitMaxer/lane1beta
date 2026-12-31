"""Strong equal-information control: interference-free Walsh multiplexing.

Deterministically assign *unused* Walsh character indices to each address's
independent tangent coefficients, using a seed/key permutation. This gives
orthogonal, physically distributed pages and exact inverse FWHT, but is
mathematically a coded flat allocation; do not claim new cognitive capacity.
Layout can change when support changes, never infer authority from a code.
"""
from dataclasses import dataclass,field
from functools import lru_cache
from hashlib import sha256,shake_256
import numpy as np
from ..hkb.contract import encode,require,name
from ..hkb.superposition import Slot,basis,_probe,values,TOL
from ..hkb.joint import factual
from .memory import free,_fields,_layout
from .walsh import fwht

@lru_cache(maxsize=32)
def assignment(width,seed,layout):
    """Derive a deterministic permutation from key and seed; no value cache.
    Choose free characters in that order. Layout changes rebuild the mapping.
    """
    used=set();result=[]
    for key,mask in layout:
        n=3*mask.bit_count()
        data=shake_256(encode(["hkb.ortho-assign.v1",seed,key])).digest(width*8)
        ranks=np.frombuffer(data,"<u8")
        order=np.argsort(ranks,kind="stable")
        selected=tuple(int(i) for i in order if int(i) not in used)[:n]
        require(len(selected)==n,"orthogonal page overflow")
        used.update(selected);result.extend(selected)
    return tuple(result)

def synthesize(x,width,indices):
    require(x.shape==(len(indices),) and len(set(indices))==len(indices),"orthogonal layout")
    a=np.zeros(width);a[list(indices)]=x
    return fwht(a)/np.sqrt(width)

@dataclass(frozen=True)
class OrthoPage:
    slots:tuple
    signal:bytes
    @property
    def vector(self):return np.frombuffer(self.signal,"<f8")
    def coefficients(self,seed):
        width=len(self.vector);idx=assignment(width,seed,_layout(self.slots))
        f=fwht(self.vector)/np.sqrt(width)
        x=f[list(idx)]
        if np.max(np.abs(synthesize(x,width,idx)-self.vector))>TOL:return None
        return x
    def decode(self,seed):
        x=self.coefficients(seed)
        return None if x is None else _fields(self.slots,x)
    def design(self,seed):
        # Only for erasure comparison. No dense matrix used during normal reads.
        width=len(self.vector);idx=assignment(width,seed,_layout(self.slots))
        a=np.zeros((len(idx),width));a[np.arange(len(idx)),list(idx)]=1
        return (fwht(a)/np.sqrt(width)).T

def _page(items,width,seed,previous):
    slots=tuple(s for s,_ in items);layout=_layout(slots)
    idx=assignment(width,seed,layout);x=np.concatenate([free(f) for _,f in items])
    old=previous.get(layout)
    if old is not None and old.slots==slots:return old,"unchanged",0
    signal=None;kind="rebuilt";changed=len(slots)
    if old is not None:
        before=old.coefficients(seed)
        if before is not None:
            delta=np.zeros_like(x);offset=0;changed=0
            for s,prior in zip(slots,old.slots,strict=True):
                n=3*s.mask.bit_count()
                if s.proof!=prior.proof:
                    d=x[offset:offset+n]-before[offset:offset+n]
                    if np.max(np.abs(d))>1e-12:
                        delta[offset:offset+n]=d;changed+=1
                offset+=n
            signal=old.vector+synthesize(delta,width,idx)
            kind="local_delta"
    if signal is None:signal=synthesize(x,width,idx)
    page=OrthoPage(slots,signal.astype("<f8").tobytes());decoded=page.decode(seed)
    if decoded is None or any(np.max(np.abs(values(decoded[s.key])-values(f)))>=TOL for s,f in items):
        page=OrthoPage(slots,synthesize(x,width,idx).astype("<f8").tobytes());decoded=page.decode(seed)
        require(decoded is not None and all(np.max(abs(values(decoded[s.key])-values(f)))<TOL for s,f in items),"orthogonal recovery")
        kind="rebuilt";changed=len(slots)
    return page,kind,changed

def _pack(items,width,seed,old):
    out=[];chunk=[];size=0
    for item in items:
        n=3*item[0].mask.bit_count()
        if chunk and size+n>width*3//4:
            out.append(_page(chunk,width,seed,old));chunk=[];size=0
        chunk.append(item);size+=n
    if chunk:out.append(_page(chunk,width,seed,old))
    return out

def _directory(body,predicates,width,seed,pages):
    return encode(["hkb.orthogonal-memory.v1",body._owner.namespace,predicates,width,seed,
                   [[(s.key,hex(s.mask),s.proof) for s in p.slots] for p in pages]])

def _digest(body,predicates,width,seed,pages):
    h=sha256(_directory(body,predicates,width,seed,pages))
    for p in pages:h.update(p.signal)
    return h.hexdigest()

@dataclass(frozen=True)
class OrthoMemory:
    owner:object
    predicates:tuple
    width:int
    seed:int
    epoch:int
    pages:tuple
    generation:str
    updates:tuple=()
    _binding:tuple=field(default=(),repr=False,compare=False)
    _validated_generation:str=field(default="",init=False,repr=False,compare=False)
    @classmethod
    def acquire(cls,body,predicates,*,width=256,seed=9413):
        basis(width)
        require(type(seed)is int and 0<=seed<2**32,"binding seed")
        require(type(predicates)is tuple and 0<len(predicates)<=32 and
                all(name(p) in body.roles for p in predicates) and len(set(predicates))==len(predicates),"predicates")
        return cls(body,tuple(sorted(predicates)),width,seed,-1,(),"",(),(body._owner,body._atlas)).refresh()
    def _same_owner(self):
        return len(self._binding)==2 and self.owner._owner is self._binding[0] and self.owner._atlas is self._binding[1]
    def current(self):
        if not self._same_owner():return False
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch
    def content_current(self):return self._same_owner() and self.generation==_digest(self.owner,self.predicates,self.width,self.seed,self.pages)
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
        result=OrthoMemory(b,self.predicates,self.width,self.seed,epoch,pages,h,
                           tuple((kind,changed,len(p.slots)) for p,kind,changed in results),self._binding)
        object.__setattr__(result,"_validated_generation",h)
        return result
    def recover(self,key):
        if not self.current():return "stale",None
        if not self.content_current():return "interference",None
        for p in self.pages:
            if key in (s.key for s in p.slots):
                rows=p.decode(self.seed)
                if not self.current():return "stale",None
                return ("recovered",rows[key]) if rows is not None else ("interference",None)
        return "missing",None
    def allocation(self):
        return {"pages":len(self.pages),"slots":sum(len(p.slots) for p in self.pages),
                "payload":sum(len(p.signal) for p in self.pages),
                "directory":len(_directory(self.owner,self.predicates,self.width,self.seed,self.pages)),
                "generation_and_epoch":len(self.generation)+8}
    def read_batch(self,keys):
        require(type(keys)is tuple and 0<len(keys)<=4096 and len(set(keys))==len(keys),"bounded unique keys")
        if not self.current():return {k:("stale",None) for k in keys}
        if not self.content_current():return {k:("interference",None) for k in keys}
        pending=set(keys);result={}
        for p in self.pages:
            selected=pending.intersection(s.key for s in p.slots)
            if selected:
                rows=p.decode(self.seed)
                result.update({k:("recovered",rows[k]) if rows is not None else ("interference",None) for k in selected})
                pending-=selected
        result.update({k:("missing",None) for k in pending})
        if not self.current() or not self.content_current():return {k:("stale",None) for k in keys}
        return result
