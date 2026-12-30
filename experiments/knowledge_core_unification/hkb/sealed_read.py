"""Opt-in generation-sealed indexed read for immutable detached HKB pages.

Whole generation checked at seal; selected page and compiled plan checked at
read. No signature or physical corruption guarantee for unqueried bytes.
The full ReadPlan API remains unchanged.
"""
from __future__ import annotations
from bisect import bisect_left,bisect_right
from dataclasses import InitVar,dataclass,field
from hashlib import sha256
import numpy as np
from .contract import encode,require
from .readplan import ReadPlan,_layout
from .superposition import Memory,Page,Slot,_field

def _page_digest(page):
    h=sha256(encode([(s.key,hex(s.mask),s.proof) for s in page.slots]))
    h.update(page.signal)
    return h.digest()

def _address_key(key):
    return (type(key) is tuple and len(key)==7 and
            all(type(k) is (int if i==2 else str) for i,k in enumerate(key)))

@dataclass(frozen=True)
class SealedMemory:
    """One validated immutable generation; sorted page starts, no unbound payload."""
    memory: Memory
    previous: InitVar[object] = None
    geometry_copy: InitVar[bool] = False
    _pages: tuple=field(init=False,repr=False,compare=False)
    _namespace: str=field(init=False,repr=False)
    _epoch: int=field(init=False)
    _generation: str=field(init=False)
    _proofs: tuple=field(init=False,repr=False)
    _starts: tuple=field(init=False,repr=False,compare=False)
    _slots: int=field(init=False,repr=False)
    _reused_geometry: int=field(init=False)

    def __post_init__(self,previous,geometry_copy):
        m=self.memory
        require(type(m) is Memory and m.current(),"stale source")
        require(type(m.pages) is tuple and m.content_current(),"invalid memory generation")
        require(previous is None or type(previous) is SealedMemory,"previous seal required")
        require(type(geometry_copy) is bool,"explicit geometry-copy mode")
        previous_proofs={}
        if (previous is not None and (previous.memory.owner is m.owner or geometry_copy)
                and previous._namespace==m.owner._owner.namespace
                and previous.memory.seed==m.seed and previous.memory.width==m.width
                and previous.memory.pages is previous._pages
                and previous.memory.generation==previous._generation):
            previous_proofs={id(page):proof for page,proof in zip(previous._pages,previous._proofs,strict=True)}
        starts,proofs=[],[]
        last,count,reused=None,0,0
        for page in m.pages:
            require(type(page) is Page and type(page.signal) is bytes and len(page.signal)==8*m.width
                    and type(page.slots) is tuple and bool(page.slots),"immutable page required")
            for slot in page.slots:
                require(type(slot) is Slot and _address_key(slot.key) and type(slot.mask) is int
                        and type(slot.proof) is str and (last is None or last<slot.key),
                        "immutable, strictly ordered address required")
                last=slot.key;count+=1
            starts.append(page.slots[0].key)
            proof=(_page_digest(page),_layout(m,page))
            if previous_proofs.get(id(page))==proof:
                reused+=1
            else:
                require(page.unbind(m.seed) is not None,"invalid page geometry")
            proofs.append(proof)
        require(m.current(),"stale source")
        object.__setattr__(self,"_pages",m.pages)
        object.__setattr__(self,"_namespace",m.owner._owner.namespace)
        object.__setattr__(self,"_epoch",m.epoch)
        object.__setattr__(self,"_generation",m.generation)
        object.__setattr__(self,"_proofs",tuple(proofs))
        object.__setattr__(self,"_starts",tuple(starts))
        object.__setattr__(self,"_slots",count)
        object.__setattr__(self,"_reused_geometry",reused)

    def reseal(self,memory):
        return SealedMemory(memory,self)

    def reseal_copy(self,memory):
        """Reuse only page geometry from an independent immutable owner.
        
        The new Memory's current source and full digest are checked as usual.
        An identical page object plus byte digest and binding layout is
        needed to skip its SVD. No prior factual authority or read plan is
        carried across owners.
        """
        return SealedMemory(memory,self,True)

    def recover(self,plan,key):
        require(type(plan) is ReadPlan,"compiled plan required")
        m=self.memory
        if not m.current():return "stale",None
        if (m.pages is not self._pages or m.epoch!=self._epoch or m.generation!=self._generation
                or m.owner._owner.namespace!=self._namespace):
            return "interference",None
        if key!=plan.key:return "wrong_address",None
        if not plan.content_current():return "interference",None
        if not _address_key(key):return "missing",None
        i=bisect_right(self._starts,key)-1
        if i<0:return "missing",None
        page=m.pages[i]
        digest,layout=self._proofs[i]
        if _page_digest(page)!=digest:return "interference",None
        j=bisect_left(page.slots,key,key=lambda s:s.key)
        if j==len(page.slots) or page.slots[j].key!=key:return "missing",None
        if plan.layout!=layout:return "stale_layout",None
        if len(plan.dual)!=m.width*4*page.slots[j].mask.bit_count()*8:return "interference",None
        dual=np.frombuffer(plan.dual,"<f8").reshape(-1,m.width)
        result=_field(page.slots[j],dual@page.vector)
        return ("recovered",result) if result is not None else ("interference",None)

    def allocation(self):
        return dict(pages=len(self._proofs),slots=self._slots,digest_bytes=32*len(self._proofs),
                    layout_bytes=64*len(self._proofs),index_wire_bytes=len(encode(self._starts)),
                    reused_geometry=self._reused_geometry)
