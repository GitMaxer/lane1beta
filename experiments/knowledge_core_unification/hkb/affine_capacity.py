"""Detached affine capacity codec. Same bound Walsh signal, reduced simplex solve.

Explicit modes budget 3 independent coefficients per known facet: two
triangle coordinates plus one ordinal. No conversion to Memory/ReadPlan,
no change of the stock codec, and no authority from geometric recovery.
Higher density sacrifices erasure resilience; use explicit mode.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
from types import MappingProxyType
from typing import ClassVar

import numpy as np

from .body import KnowledgeBody
from .contract import encode,name,integer,require
from .erasure import restore
from .joint import factual
from .superposition import Slot,TOL,_probe,basis,values

CODEC="hkb.affine-memory.v1"
_MODES=MappingProxyType({"redundant":144,"balanced":156,"dense":192})


def free_cap(width,mode):
    require(type(width) is int and width in (256,512) and type(mode) is str
            and mode in _MODES,"affine width and explicit mode")
    return _MODES[mode]*(width//256)


def _valid_key(key):
    if type(key) is not tuple or len(key)!=7:return False
    try:
        for i,k in enumerate(key):
            integer(k) if i==2 else name(k)
        return True
    except (TypeError,ValueError,OverflowError):return False


@dataclass(frozen=True)
class AffineBlock:
    slots:tuple
    payload:bytes

    def __post_init__(self):
        require(type(self.slots) is tuple and bool(self.slots)
                and type(self.payload) is bytes and len(self.payload) in (2048,4096),
                "immutable affine block")
        last=None
        for slot in self.slots:
            require(type(slot) is Slot and _valid_key(slot.key) and type(slot.mask) is int
                    and 0<slot.mask<1<<64 and type(slot.proof) is str
                    and len(slot.proof)==64 and all(c in '0123456789abcdef' for c in slot.proof)
                    and (last is None or last<slot.key),"ordered affine directory")
            last=slot.key
        require(sum(4*s.mask.bit_count() for s in self.slots)<=len(self.payload)//8,
                "affine raw-column budget")

    @property
    def vector(self):
        return np.frombuffer(self.payload,dtype="<f8")

    def decode(self,seed):
        # The existing simplex erasure oracle supports zero erasures too.
        signal=self.vector
        if not np.isfinite(signal).all():return None
        return restore(self.slots,seed,signal,simplex=True)


def _build(items,width,seed,previous):
    slots=tuple(s for s,_ in items)
    if slots in previous:
        return [previous[slots]]
    v=sum(s.columns(width,seed)@values(f) for s,f in items)
    page=AffineBlock(slots,v.astype("<f8").tobytes())
    recovered=page.decode(seed)
    if recovered is not None and all(
            np.max(abs(values(recovered[s.key])-values(f)))<TOL for s,f in items):
        return [page]
    require(len(items)>1,"affine single field not recoverable")
    mid=len(items)//2
    return _build(items[:mid],width,seed,previous)+_build(items[mid:],width,seed,previous)


def _pack(items,width,seed,mode,previous):
    cap=free_cap(width,mode)
    groups=[];group=[];used=0
    for item in items:
        cost=3*item[0].mask.bit_count()
        # A field cannot be split across independent addresses. Select a
        # denser mode or wider bank instead of silently exceeding the cap.
        require(cost<=cap,"single affine field exceeds selected mode")
        if group and used+cost>cap:
            groups.append(group);group=[];used=0
        group.append(item);used+=cost
    if group:groups.append(group)
    return tuple(page for group in groups for page in _build(group,width,seed,previous))


def _directory(body,predicates,width,seed,mode,blocks):
    return encode([CODEC,body._owner.namespace,predicates,width,seed,mode,free_cap(width,mode),
                   [[(s.key,hex(s.mask),s.proof) for s in p.slots] for p in blocks]])


def _generation(body,predicates,width,seed,mode,blocks):
    h=sha256(_directory(body,predicates,width,seed,mode,blocks))
    for p in blocks:h.update(p.payload)
    return h.hexdigest()


@dataclass(frozen=True)
class AffineMemory:
    """Independent codec domain; blocks deliberately not stock Memory.pages."""
    codec:ClassVar[str]=CODEC
    owner:KnowledgeBody
    predicates:tuple
    width:int
    seed:int
    mode:str
    epoch:int
    blocks:tuple
    generation:str
    _validated_generation:str=field(default='',init=False,repr=False,compare=False)

    def __post_init__(self):
        cap=free_cap(self.width,self.mode)
        require(type(self.owner) is KnowledgeBody and type(self.seed) is int
                and 0<=self.seed<2**32,'typed owner and seed')
        require(type(self.predicates) is tuple and 0<len(self.predicates)<=32
                and all(name(p) in self.owner.roles for p in self.predicates)
                and self.predicates==tuple(sorted(set(self.predicates))),
                'canonical affine predicates')
        require(type(self.epoch) is int and self.epoch>=-1 and type(self.blocks) is tuple
                and type(self.generation) is str,'affine generation type')
        require((self.epoch==-1 and not self.blocks and not self.generation)
                or (self.epoch>=0 and len(self.generation)==64
                    and all(c in '0123456789abcdef' for c in self.generation)),
                'affine generation value')
        last=None
        for block in self.blocks:
            require(type(block) is AffineBlock and len(block.payload)==8*self.width
                    and sum(3*s.mask.bit_count() for s in block.slots)<=cap,
                    'affine block width/mode')
            for slot in block.slots:
                require(last is None or last<slot.key,'affine block ordering')
                last=slot.key

    @classmethod
    def acquire(cls,body,predicates,*,width=256,seed=9413,mode):
        free_cap(width,mode)
        basis(width)
        require(type(body) is KnowledgeBody and type(seed) is int and 0<=seed<2**32,
                "typed owner and seed")
        require(type(predicates) is tuple and 0<len(predicates)<=32
                and all(name(p) in body.roles for p in predicates)
                and len(set(predicates))==len(predicates),"affine predicates")
        return cls(body,tuple(sorted(predicates)),width,seed,mode,-1,(),"").refresh()

    def current(self):
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch

    def content_current(self):
        try:
            if type(self.blocks) is not tuple:return False
            last=None
            cap=free_cap(self.width,self.mode)
            for block in self.blocks:
                if type(block) is not AffineBlock or len(block.payload)!=8*self.width:
                    return False
                if sum(3*s.mask.bit_count() for s in block.slots)>cap:
                    return False
                for s in block.slots:
                    if last is not None and not last<s.key:return False
                    last=s.key
            return self.generation==_generation(self.owner,self.predicates,self.width,self.seed,
                                               self.mode,self.blocks)
        except (TypeError,ValueError,OverflowError):
            return False

    def refresh(self):
        intact=self.content_current()
        # Only a generation actually built and validated against Atlas can
        # supply reusable blocks. dataclasses.replace resets init=False seal;
        # a rehashed syntactically valid clone must rebuild from facts.
        trusted=intact and self._validated_generation==self.generation
        if self.current() and trusted:return self
        b=self.owner;epoch=b._atlas.epoch
        items=[]
        for prefix in sorted(b._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:continue
            left,right=b.roles[pred]
            key=prefix+(right if role==left else left,)
            f=factual(b,_probe(key))
            if f.paired.rows:items.append((Slot.from_facts(key,f),f.paired))
        old={p.slots:p for p in self.blocks} if trusted else {}
        blocks=_pack(items,self.width,self.seed,self.mode,old)
        generation=_generation(b,self.predicates,self.width,self.seed,self.mode,blocks)
        require(b._atlas.epoch==epoch,"concurrent modification")
        result=AffineMemory(b,self.predicates,self.width,self.seed,self.mode,epoch,blocks,generation)
        object.__setattr__(result,'_validated_generation',generation)
        return result

    def recover(self,key):
        if not self.current():return "stale",None
        if not self.content_current():return "interference",None
        if not _valid_key(key):return "missing",None
        for block in self.blocks:
            for slot in block.slots:
                if slot.key!=key:continue
                recovered=block.decode(self.seed)
                if recovered is None:return "interference",None
                # The decoded values alone do not authorize a fact. Verify the
                # current witness independently; never feed it into decoding.
                f=factual(self.owner,_probe(key))
                if (not self.current() or Slot.from_facts(key,f)!=slot
                        or np.max(abs(values(recovered[key])-values(f.paired)))>TOL):
                    return "interference",None
                return "recovered",recovered[key]
        return "missing",None

    def allocation(self):
        return dict(codec=CODEC,mode=self.mode,free_cap=free_cap(self.width,self.mode),
                    blocks=len(self.blocks),slots=sum(len(p.slots) for p in self.blocks),
                    payload=sum(len(p.payload) for p in self.blocks),
                    directory=len(_directory(self.owner,self.predicates,self.width,self.seed,self.mode,self.blocks)),
                    generation_and_epoch=len(self.generation)+8)
