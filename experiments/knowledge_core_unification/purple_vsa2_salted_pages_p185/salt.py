"""Deterministic page-local lexical code reconditioning, exact certificate."""
from dataclasses import dataclass,field
from types import MappingProxyType
from hashlib import sha256
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin
from ..purple_vsa2_bounded_decision_p167.decision import SupportIndex
from ..purple_vsa2_packed_global_p147.packed import Codes
from ..purple_vsa2_page_density_p181.wide import Page

@dataclass(frozen=True)
class Signal:
    blob:bytes
    @property
    def vector(self):return np.frombuffer(self.blob,dtype='<i4')

@dataclass(frozen=True)
class SaltPage:
    memory:SenseMemory
    seed:int
    layout:tuple
    salts:tuple
    pages:tuple
    labels:tuple
    _index:object=field(repr=False,compare=False)
    pin:str
    attempts:int
    changed:int
    failed:int
    width:int=256
    cap:int=24
    @classmethod
    def compile(cls,m,seed,previous=None):
        if previous is not None and previous.seed!=seed:raise ValueError('scope')
        # Same sealed group policy, not the numerical Compiled pages of the reference.
        layout=list(previous.layout) if previous is not None else [];old={k for _,cells in layout for k in cells};new=sorted({(r.lexical,r.domain) for r in m.rows}-old)
        for d in sorted({b for a,b in new}):
            keys=[k for k in new if k[1]==d]
            for i in range(0,len(keys),24):layout.append((d,tuple(keys[i:i+24])))
        labels=tuple(sorted({r.sense for r in m.rows}));g=Compiled(SenseMemory(),256,seed);C=np.stack([g.code('sense',s) for s in labels]).astype(np.int16);matrix=C.T.astype(np.float32);ix={s:i for i,s in enumerate(labels)};support=SupportIndex(m);salts=[];pages=[];idx={};attempts=changes=failed=0
        def certify(cells,salt):
            binds={k:g.code('lexical' if salt==0 else f'lexical-salt-{salt}',k[0]).astype(np.int16)*g.code('domain',k[1]).astype(np.int16) for k in cells};unresolved={k for k in cells if support.support(k)[0]=='qualified'};v=np.zeros(256,np.int16)
            for k in unresolved:v+=binds[k]*C[ix[support.support(k)[1]]]
            original=v.astype('<i4').tobytes()
            while unresolved:
                ks=sorted(unresolved);V=np.stack([v*binds[k] for k in ks]).astype(np.float32)@matrix;assert np.array_equal(V,np.rint(V)) and np.max(np.abs(V))<=24*256;n=len(labels);best=n-1-np.argmax(V[:,::-1],axis=1);top=V[np.arange(len(V)),best];second=np.partition(V,n-2,axis=1)[:,n-2] if n>1 else np.zeros(len(V));accepted=[]
                for i,k in enumerate(ks):
                    label=labels[int(best[i])];st,t=support.support(k)
                    if top[i]>=128 and top[i]-second[i]>=64 and st=='qualified' and t==label:accepted.append((k,label))
                if not accepted:return False,original
                for k,s in accepted:v-=binds[k]*C[ix[s]];unresolved.remove(k)
            return True,original
        for i,(d,cells) in enumerate(layout):
            origin=previous.salts[i] if previous is not None and i<len(previous.salts) else 0;chosen=origin;first=None;ok=False
            for salt in (origin,*(s for s in range(8) if s!=origin)):
                ok,blob=certify(cells,salt);attempts+=1
                if first is None:first=blob
                if ok:chosen=salt;break
            if not ok:failed+=1;blob=first
            if chosen!=origin:changes+=1
            salts.append(chosen);pages.append(Signal(blob));idx.update((k,i) for k in cells)
        pin=_pin(('P185',seed,m.digest,tuple(layout),tuple(salts),tuple(sha256(p.blob).hexdigest() for p in pages)))
        return cls(m,seed,tuple(layout),tuple(salts),tuple(pages),labels,MappingProxyType(idx),pin,attempts,changes,failed)
    def lexkey(self,k):return ('lexical',f'{self.salts[self._index[k]]}:{k[0]}')
@dataclass(frozen=True)
class Packed:
    page:SaltPage
    labels:tuple=field(init=False)
    code_blob:bytes=field(init=False,repr=False)
    pin:str=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    packed:bool=True
    def __post_init__(self):
        p=self.page;entries=tuple(sorted({p.lexkey(k) for k in p._index}|{('domain',b) for a,b in p._index}|{('sense',s) for s in p.labels}));g=Compiled(SenseMemory(),256,p.seed)
        def make(k,v):
            if k!='lexical':return g.code(k,v)
            salt,name=v.split(':',1);return g.code('lexical' if salt=='0' else f'lexical-salt-{salt}',name)
        blob=np.packbits(np.stack([make(k,v)>0 for k,v in entries]),axis=1,bitorder='little').tobytes();object.__setattr__(self,'labels',p.labels);object.__setattr__(self,'_index',MappingProxyType({x:i for i,x in enumerate(entries)}));object.__setattr__(self,'code_blob',blob);object.__setattr__(self,'pin',_pin(('P185-code',p.pin)))
    decode=Codes.decode
    def allocation(self):
        signal=sum(len(p.blob) for p in self.page.pages);code=len(self.code_blob);return dict(signal_bytes=signal,packed_code_bytes=code,total=signal+code,salt_metadata_bytes=len(self.page.salts))
