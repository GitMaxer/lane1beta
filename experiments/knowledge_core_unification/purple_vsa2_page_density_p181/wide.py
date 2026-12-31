"""Sealed variable page density research object and exact code storage."""
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin
from ..purple_vsa2_packed_global_p147.packed import Codes
@dataclass(frozen=True)
class Page:
    memory:SenseMemory
    seed:int
    width:int
    cap:int
    layout:tuple
    pages:tuple=field(init=False,repr=False)
    labels:tuple=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    pin:str=field(init=False)
    def __post_init__(self):
        if type(self.memory) is not SenseMemory or self.cap not in (8,16,24,32) or self.width not in (256,512) or self.cap*self.width>32767:raise ValueError('bounded density')
        idx={};pages=[];grouped={}
        for r in self.memory.rows:grouped.setdefault((r.lexical,r.domain),[]).append(r)
        position={r.source:i for i,r in enumerate(self.memory.rows)}
        for i,(d,keys) in enumerate(self.layout):
            if not 1<=len(keys)<=self.cap:raise ValueError('sealed cap')
            for k in keys:
                if k[1]!=d or k in idx:raise ValueError('logical address')
                idx[k]=i
            rows=tuple(sorted((r for k in keys for r in grouped.get(k,())),key=lambda r:position[r.source]));pages.append(Compiled(SenseMemory(rows),self.width,self.seed))
        if not set(grouped)<=set(idx):raise ValueError('unplaced keys')
        labels=tuple(sorted({r.sense for r in self.memory.rows}));object.__setattr__(self,'labels',labels);object.__setattr__(self,'pages',tuple(pages));object.__setattr__(self,'_index',MappingProxyType(idx));object.__setattr__(self,'pin',_pin(('P181',self.seed,self.width,self.cap,self.memory.digest,self.layout,tuple(p.pin for p in pages))))
    @classmethod
    def compile(cls,m,seed,width,cap,previous=None):
        if previous is not None and (previous.seed,previous.width,previous.cap)!=(seed,width,cap):raise ValueError('foreign previous layout')
        layout=list(previous.layout) if previous is not None else [];old={k for _,cells in layout for k in cells};new=sorted({(r.lexical,r.domain) for r in m.rows}-old)
        for d in sorted({b for a,b in new}):
            keys=[k for k in new if k[1]==d]
            for i in range(0,len(keys),cap):layout.append((d,tuple(keys[i:i+cap])))
        return cls(m,seed,width,cap,tuple(layout))
@dataclass(frozen=True)
class Packed:
    page:Page
    labels:tuple=field(init=False)
    code_blob:bytes=field(init=False,repr=False)
    pin:str=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    packed:bool=True
    def __post_init__(self):
        p=self.page;entries=tuple(sorted({('lexical',a) for a,b in p._index}|{('domain',b) for a,b in p._index}|{('sense',s) for s in p.labels}));g=Compiled(SenseMemory(),p.width,p.seed);blob=np.packbits(np.stack([g.code(k,v)>0 for k,v in entries]),axis=1,bitorder='little').tobytes();object.__setattr__(self,'labels',p.labels);object.__setattr__(self,'_index',MappingProxyType({x:i for i,x in enumerate(entries)}));object.__setattr__(self,'code_blob',blob);object.__setattr__(self,'pin',_pin(('P181-code',p.pin)))
    decode=Codes.decode
