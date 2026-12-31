"""Read-only sign-code storage, exact bounded global score arithmetic."""
from dataclasses import dataclass,field
from types import MappingProxyType
import numpy as np
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_context_sense_p124.sense import Compiled,_pin

@dataclass(frozen=True)
class Codes:
    page:Stable
    packed:bool
    labels:tuple=field(init=False)
    code_blob:bytes=field(init=False,repr=False)
    pin:str=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.page) is not Stable or type(self.packed) is not bool:raise ValueError('typed stable codebook')
        p=self.page
        entries=tuple(sorted({('lexical',a) for a,b in p._index}|{('domain',b) for a,b in p._index}|{('sense',s) for s in p.labels}))
        g=Compiled(p.memory.__class__(),p.width,p.seed)
        codes=np.stack([g.code(k,v) for k,v in entries]).astype(np.int16) if entries else np.empty((0,p.width),np.int16)
        blob=np.packbits(codes>0,axis=1,bitorder='little').tobytes() if self.packed else codes.astype('<i2').tobytes()
        object.__setattr__(self,'labels',p.labels);object.__setattr__(self,'_index',MappingProxyType({x:i for i,x in enumerate(entries)}));object.__setattr__(self,'code_blob',blob)
        object.__setattr__(self,'pin',_pin(('P147',p.pin,self.packed)))
    def decode(self):
        n=len(self._index);w=self.page.width
        if not self.packed:return np.frombuffer(self.code_blob,dtype='<i2').reshape(n,w)
        bits=np.unpackbits(np.frombuffer(self.code_blob,dtype=np.uint8).reshape(n,w//8),axis=1,bitorder='little')
        return bits.astype(np.int16)*2-1
    def read_batch(self,keys,*,expected_page,expected_code):
        if expected_page!=self.page.pin or expected_code!=self.pin:raise ValueError('stale codebook')
        p=self.page;c=self.decode();si=[self._index['sense',s] for s in self.labels];matrix=c[si].T
        # Max page support is CAP=8; int16 bound 8*512=4096.
        z=[];ix=[];out=[None]*len(keys);scores=[None]*len(keys);truths={}
        for i,(a,b) in enumerate(keys):
            st,t=p.memory.support(a,b)
            if st!='qualified':out[i]=(st,None);continue
            j=p._index.get((a,b))
            if j is None:out[i]=('unknown_sense',None);continue
            vec=p.pages[j].vector
            if np.max(np.abs(vec))>8:raise ValueError('score bound')
            z.append(vec.astype(np.int16)*c[self._index['lexical',a]]*c[self._index['domain',b]])
            ix.append(i);truths[i]=t
        if z:
            vals=np.stack(z)@matrix
            for i,v in zip(ix,vals):
                raw=tuple(map(int,v));scores[i]=raw
                ranks=sorted(zip(raw,self.labels),reverse=True)
                out[i]=('candidate_only',ranks[0][1]) if ranks and ranks[0][0]>=p.width//2 and (len(ranks)==1 or ranks[0][0]-ranks[1][0]>=p.width//4) and ranks[0][1]==truths[i] else ('interference',None)
        return tuple(out),tuple(scores)
