"""Small bounded layout-only Walsh index plans for large compressed M.
Avoid global LRU thrash, no remembered field values. Reuse an exact layout
across a current new M generation; missing plans derive layout normally.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode,require
from .manifold import ManifoldMemory,_layout,_assignment
from .lazy_restriction import LazyRestrictionMemory

def _pin(memory,page):
    return sha256(encode(["hkb.manifold-index.v1",memory.owner._owner.namespace,memory.width,
                         memory.seed,_layout(page.slots)])).hexdigest()

def _checksum(owner,width,seed,entries):
    h=sha256(encode(["hkb.manifold-index-plan.v1",owner,width,seed,
                     [(k,len(v)) for k,v in entries]]))
    for k,v in entries:h.update(v)
    return h.hexdigest()
@dataclass(frozen=True)
class IndexPlan:
    owner:str
    width:int
    seed:int
    entries:tuple
    checksum:str
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    @classmethod
    def compile(cls,memory,*,max_bytes=1<<20):
        require(type(memory) in (ManifoldMemory,LazyRestrictionMemory) and memory.current() and memory.content_current()
                and type(max_bytes)is int and 0<=max_bytes<=1<<24,"bounded current memory")
        owner=memory.owner._owner.namespace
        entries=[];budget=0
        # Deterministic first-page allocation; no selection on query answers.
        # Per-entry budget includes key bytes and encoded length overhead.
        for p in memory.pages:
            count=sum(s.count for s in p.slots)
            cost=64+16+2*count
            if budget+cost>max_bytes:continue
            k=_pin(memory,p)
            v=np.asarray(_assignment(memory.width,memory.seed,_layout(p.slots)),dtype="<u2").tobytes()
            entries.append((k,v));budget+=cost
        while True:
            t=tuple(entries);h=_checksum(owner,memory.width,memory.seed,t)
            p=cls(owner,memory.width,memory.seed,t,h);object.__setattr__(p,"_seal",h)
            if p.nbytes()<=max_bytes:return p
            require(bool(entries),"index budget below header")
            entries.pop()
    def verified_entries(self,memory):
        if (type(memory) not in (ManifoldMemory,LazyRestrictionMemory) or not memory.current() or not memory.content_current()
            or (self.owner,self.width,self.seed)!=(memory.owner._owner.namespace,memory.width,memory.seed)
            or self._seal!=self.checksum or self.checksum!=_checksum(self.owner,self.width,self.seed,self.entries)
            or len(dict(self.entries))!=len(self.entries)):
            return None
        return dict(self.entries)
    def nbytes(self):
        return len(encode([self.owner,self.width,self.seed,[(k,len(v)) for k,v in self.entries]]))+sum(len(v) for _,v in self.entries)+len(self.checksum)

def indices(memory,page,entries):
    raw=entries.get(_pin(memory,page))
    if raw is None:return None
    n=sum(s.count for s in page.slots)
    require(len(raw)==2*n,"bad assignment length")
    out=np.frombuffer(raw,"<u2")
    require(len(set(map(int,out)))==n and (not n or int(out.max())<memory.width),"bad assignment")
    return out
