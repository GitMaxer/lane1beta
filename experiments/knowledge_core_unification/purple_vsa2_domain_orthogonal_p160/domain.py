"""Domain-qualified numeric sense code; independent external support veto."""
from dataclasses import dataclass,field
from types import MappingProxyType
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable

def hadamard(w):
    z=np.ones((1,1),dtype=np.int16)
    while len(z)<w:z=np.block([[z,z],[z,-z]])
    return z
@dataclass(frozen=True)
class DomainReader:
    memory:SenseMemory
    seed:int
    layout:tuple
    mode:str
    registry:tuple
    vectors:tuple=field(init=False,repr=False)
    _index:object=field(init=False,repr=False,compare=False)
    _labs:object=field(init=False,repr=False,compare=False)
    _codes:object=field(init=False,repr=False,compare=False)
    pin:str=field(init=False)
    theta:str=field(init=False)
    width:int=256
    def __post_init__(self):
        if self.mode not in ('random','walsh') or self.width!=256:raise ValueError('domain code mode')
        g=Compiled(SenseMemory(),256,self.seed);H=hadamard(256);reg={d:tuple(labels) for d,labels in self.registry};idx={};vec=[];codes={};labs={}
        if len(reg)!=len(self.registry):raise ValueError('domain duplicate')
        active={(r.domain,r.sense) for r in self.memory.rows}
        if any(len(set(ls))!=len(ls) or len(ls)>256 for ls in reg.values()) or not active<={(d,s) for d,ls in reg.items() for s in ls}:raise ValueError('domain address capacity')
        for d,ls in reg.items():
            labels=tuple(s for s in ls if (d,s) in active);labs[d]=labels
            # bytes immutable; no scored results retained.
            codes[d]=np.stack([H[ls.index(s)] if self.mode=='walsh' else g.code('sense',s).astype(np.int16) for s in labels]).astype('<i2').tobytes() if labels else b''
        for i,(d,keys) in enumerate(self.layout):
            z=np.zeros(256,np.int32)
            for k in keys:
                if k[1]!=d or k in idx:raise ValueError('scope-local layout')
                idx[k]=i;st,s=self.memory.support(*k)
                if st=='qualified':
                    c=H[reg[d].index(s)] if self.mode=='walsh' else g.code('sense',s)
                    z+=g.code('lexical',k[0])*g.code('domain',d)*c
            vec.append(z.astype('<i4').tobytes())
        object.__setattr__(self,'_index',MappingProxyType(idx));object.__setattr__(self,'_labs',MappingProxyType(labs));object.__setattr__(self,'_codes',MappingProxyType(codes));object.__setattr__(self,'vectors',tuple(vec));theta=_pin(('P160',self.seed,self.width,self.mode));object.__setattr__(self,'theta',theta);object.__setattr__(self,'pin',_pin((theta,self.memory.digest,self.layout,self.registry,tuple(x.hex() for x in vec))))
    @classmethod
    def compile(cls,m,seed,layout,mode,previous=None):
        reg={d:list(ls) for d,ls in previous.registry} if previous is not None else {}
        if previous is not None and (previous.seed!=seed or previous.mode!=mode or layout[:len(previous.layout)]!=previous.layout):raise ValueError('foreign domain layout')
        for d in sorted({r.domain for r in m.rows}):
            ls=reg.setdefault(d,[]);ls.extend(sorted({r.sense for r in m.rows if r.domain==d}-set(ls)))
        return cls(m,seed,layout,mode,tuple((d,tuple(ls)) for d,ls in sorted(reg.items())))
    def read(self,lex,d):
        st,truth=self.memory.support(lex,d)
        if st!='qualified':return st,None
        i=self._index.get((lex,d));labels=self._labs.get(d,())
        if i is None or not labels:return 'unknown_sense',None
        g=Compiled(SenseMemory(),256,self.seed);z=np.frombuffer(self.vectors[i],dtype='<i4').astype(np.int16)*g.code('lexical',lex).astype(np.int16)*g.code('domain',d).astype(np.int16)
        vals=np.frombuffer(self._codes[d],dtype='<i2').reshape(len(labels),256)@z
        votes=sorted(zip(map(int,vals),labels),reverse=True)
        if votes[0][0]<128 or len(votes)>1 and votes[0][0]-votes[1][0]<64 or votes[0][1]!=truth:return 'interference',None
        return 'candidate_only',votes[0][1]
    def allocation(self):
        keys=set(self._index);sign=(len({a for a,d in keys})+len({d for a,d in keys}))*32
        sense=sum(len(ls)*(32 if self.mode=='random' else 2) for _,ls in self.registry)
        return dict(signal_bytes=sum(map(len,self.vectors)),packed_code_bytes=sign+sense,total=sum(map(len,self.vectors))+sign+sense,actual_dense_code_bytes=sum(map(len,self._codes.values())))
