"""Deterministic codebook lifecycle; immutable sign rows, no learned labels cached."""
from dataclasses import dataclass,field
from types import MappingProxyType
import numpy as np
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_incremental_pages_p150.refresh import Refresh
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Compiled,SenseMemory,_pin

@dataclass(frozen=True)
class Reuse:
    page:object
    labels:tuple
    code_blob:bytes=field(repr=False)
    pin:str
    _index:object=field(repr=False,compare=False)
    reused:int
    added:int
    removed:int
    packed:bool=True
    @classmethod
    def compile(cls,page,previous=None):
        if type(page) not in (Stable,Refresh):raise ValueError('typed stable page')
        if previous is not None and (type(previous) not in (Codes,cls) or previous.page.width!=page.width or previous.page.seed!=page.seed or not previous.packed or previous.page.theta!=page.theta):raise ValueError('foreign codebook namespace')
        entries=tuple(sorted({('lexical',a) for a,b in page._index}|{('domain',b) for a,b in page._index}|{('sense',s) for s in page.labels}))
        old=previous._index if previous is not None else {};n=page.width//8;idx=MappingProxyType({x:i for i,x in enumerate(entries)})
        reused=sum(e in old for e in entries);removed=sum(e not in idx for e in old)
        if previous is not None and tuple(old)==entries:blob=previous.code_blob
        else:
            G=Compiled(SenseMemory(),page.width,page.seed);parts=[]
            for k,v in entries:
                i=old.get((k,v))
                parts.append(previous.code_blob[i*n:(i+1)*n] if i is not None else np.packbits(G.code(k,v)>0,bitorder='little').tobytes())
            blob=b''.join(parts)
        return cls(page,page.labels,blob,_pin(('P147',page.pin,True)),idx,reused,len(entries)-reused,removed)
    decode=Codes.decode
    read_batch=Codes.read_batch
