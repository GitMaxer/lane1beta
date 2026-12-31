"""One checked layout-only demixer per page, optionally reused across revisions.

No page values are held by a plan. The same inverse is shared by all addresses,
and a batch performs one multiply plus one residual check per requested page.
Costs include dense design and inverse storage; this is a throughput option,
not a storage win. The digest is an accidental corruption check, not a signature.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..hkb.contract import encode, require
from ..hkb.superposition import LIMIT,TOL
from .memory import TangentMemory, design, _fields, _layout

def _pin(memory,page):
    return sha256(encode(["tangent.plan.v1",memory.owner._owner.namespace,
                         memory.width,memory.seed,_layout(page.slots)])).hexdigest()

def _digest(pin,forward,dual):
    return sha256(pin.encode()+forward+dual).hexdigest()

@dataclass(frozen=True)
class PagePlan:
    pin: str
    forward: bytes
    dual: bytes
    checksum: str
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    @classmethod
    def compile(cls,memory,page,*,lean=False):
        require(type(memory)is TangentMemory and memory.current() and memory.content_current()
                and any(p is page for p in memory.pages) and type(lean)is bool,"current page only")
        a=design(page.slots,memory.width,memory.seed)
        u,s,v=np.linalg.svd(a,full_matrices=False)
        require(len(s)==a.shape[1] and s[-1]>0 and s[0]<=LIMIT*s[-1],"rank")
        d=(v.T/s)@u.T
        require(np.max(np.abs(d@a-np.eye(a.shape[1])))<1e-10,"unresolved interference")
        pin=_pin(memory,page)
        f=b"" if lean else a.astype("<f8").tobytes();db=d.astype("<f8").tobytes()
        result=cls(pin,f,db,_digest(pin,f,db))
        object.__setattr__(result,"_seal",result.checksum)
        return result
    def nbytes(self):
        return len(self.pin)+len(self.checksum)+len(self.forward)+len(self.dual)
    def recover(self,memory,page):
        if not memory.current():return "stale",None
        if not memory.content_current():return "interference",None
        return self._recover_current(memory,page)
    def _recover_current(self,memory,page):
        if not any(p is page for p in memory.pages) or self.pin!=_pin(memory,page):return "stale_layout",None
        if self._seal!=self.checksum or self.checksum!=_digest(self.pin,self.forward,self.dual):return "bad_plan",None
        n=sum(s.mask.bit_count()*3 for s in page.slots);width=memory.width
        if len(self.forward) not in (0,width*n*8) or len(self.dual)!=width*n*8:return "bad_plan",None
        a=np.frombuffer(self.forward,"<f8").reshape(width,n) if self.forward else design(page.slots,width,memory.seed)
        d=np.frombuffer(self.dual,"<f8").reshape(n,width)
        x=d@page.vector
        if not np.isfinite(x).all() or np.max(np.abs(a@x-page.vector))>TOL:return "interference",None
        rows=_fields(page.slots,x)
        return ("recovered",rows) if rows is not None else ("interference",None)

def read_batch(memory,keys,plans=()):
    """Bounded batch: validate generation once, one solve per relevant page."""
    require(type(memory)is TangentMemory and type(keys)is tuple and 0<len(keys)<=4096
            and len(set(keys))==len(keys),"bounded unique keys")
    if not memory.current():return {k:("stale",None) for k in keys}
    if not memory.content_current():return {k:("interference",None) for k in keys}
    by_pin={p.pin:p for p in plans}
    require(len(by_pin)==len(plans) and all(type(p)is PagePlan for p in plans),"unique layout plans")
    pending=set(keys);result={}
    for page in memory.pages:
        selected=pending.intersection(s.key for s in page.slots)
        if not selected:continue
        plan=by_pin.get(_pin(memory,page))
        if plan is not None:
            status,rows=plan._recover_current(memory,page)
        else:
            rows=page.decode(memory.seed);status="recovered" if rows is not None else "interference"
        for k in selected:result[k]=(status,rows[k] if rows is not None else None)
        pending-=selected
    for k in pending:result[k]=("missing",None)
    if not memory.current() or not memory.content_current():return {k:("stale",None) for k in keys}
    return result
