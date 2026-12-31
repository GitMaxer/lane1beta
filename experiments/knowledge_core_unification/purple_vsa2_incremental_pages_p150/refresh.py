"""Append-only sealed page refresh. Numerical page identity, never cached answers."""
from dataclasses import dataclass,field
from types import MappingProxyType
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable,CAP,scores
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin

@dataclass(frozen=True)
class Refresh:
    memory:SenseMemory
    width:int
    seed:int
    layout:tuple
    pages:tuple
    labels:tuple
    theta:str
    pin:str
    _index:object=field(repr=False,compare=False)
    @classmethod
    def compile(cls,m,width,seed,previous=None):
        if type(m) is not SenseMemory or width not in (256,512) or type(seed) is not int:raise ValueError('typed fixed pages')
        if previous is not None and (type(previous) not in (Stable,cls) or previous.width!=width or previous.seed!=seed or getattr(previous,'reserve',False)):
            raise ValueError('foreign previous fixed layout')
        layout=list(previous.layout) if previous is not None else [];idx={k:i for i,(_,cells) in enumerate(layout) for k in cells}
        grouped={}
        for r in m.rows:grouped.setdefault((r.lexical,r.domain),[]).append(r)
        fresh=sorted(set(grouped)-set(idx))
        for domain in sorted({d for _,d in fresh}):
            keys=[k for k in fresh if k[1]==domain]
            for i in range(0,len(keys),CAP):
                cells=tuple(keys[i:i+CAP]);j=len(layout);layout.append((domain,cells));idx.update((k,j) for k in cells)
        # preserve global canonical row order, including if caller provided a non-canonical tuple.
        positions={r.source:i for i,r in enumerate(m.rows)};pages=[]
        for i,(_,cells) in enumerate(layout):
            rows=tuple(sorted((r for k in cells for r in grouped.get(k,())),key=lambda r:positions[r.source]))
            if previous is not None and i<len(previous.pages) and previous.pages[i].memory.rows==rows:
                pages.append(previous.pages[i])
            else:pages.append(Compiled(SenseMemory(rows),width,seed))
        theta=previous.theta if previous is not None else Compiled(SenseMemory(),width,seed).theta
        labels=tuple(sorted({r.sense for r in m.rows}));layout=tuple(layout);pages=tuple(pages)
        pin=_pin((theta,m.digest,False,layout,tuple(c.pin for c in pages)))
        return cls(m,width,seed,layout,pages,labels,theta,pin,MappingProxyType(idx))
    def read(self,lex,domain):
        st,truth=self.memory.support(lex,domain)
        if st!='qualified':return st,None
        idx=self._index.get((lex,domain))
        if idx is None:return 'unknown_sense',None
        v=scores(self.pages[idx],lex,domain,self.labels)
        if not v or v[0][0]<self.width//2 or len(v)>1 and v[0][0]-v[1][0]<self.width//4 or v[0][1]!=truth:return 'interference',None
        return 'candidate_only',v[0][1]
