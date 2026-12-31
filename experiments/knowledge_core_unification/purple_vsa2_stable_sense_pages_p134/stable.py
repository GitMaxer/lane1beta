"""Append-only logical sense-page layout, optional numerical margin reserve."""
from dataclasses import dataclass,field
from types import MappingProxyType
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin
CAP=8

def scores(page,lex,domain,labels):
    z=page.vector*page.code("lexical",lex)*page.code("domain",domain)
    return sorted(((int(z.astype(np.int64)@page.code("sense",s).astype(np.int64)),s) for s in labels),reverse=True)

def provisional(memory,cells,width,seed,labels,reserve):
    local=SenseMemory(tuple(r for r in memory.rows if (r.lexical,r.domain) in cells))
    C=Compiled(local,width,seed)
    if reserve:
        ok=True
        for a,b in cells:
            status,s=memory.support(a,b)
            if status!="qualified":continue
            votes=scores(C,a,b,labels)
            if not votes or votes[0][1]!=s or votes[0][0]<.75*width or len(votes)>1 and votes[0][0]-votes[1][0]<.5*width:
                ok=False;break
        if not ok and len(cells)>1:
            cut=len(cells)//2
            return provisional(memory,cells[:cut],width,seed,labels,reserve)+provisional(memory,cells[cut:],width,seed,labels,reserve)
        if not ok:raise ValueError("isolated cell failed reserve")
    return [tuple(cells)]

@dataclass(frozen=True)
class Stable:
    memory:SenseMemory
    width:int
    seed:int
    reserve:bool
    layout:tuple
    pages:tuple=field(init=False,repr=False)
    labels:tuple=field(init=False)
    theta:str=field(init=False)
    pin:str=field(init=False)
    _index:object=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        if type(self.memory) is not SenseMemory or self.width not in (256,512) or type(self.reserve) is not bool or type(self.layout) is not tuple:
            raise ValueError("typed stable sense pages")
        labels=tuple(sorted({r.sense for r in self.memory.rows}));active={(r.lexical,r.domain) for r in self.memory.rows}
        idx={};pages=[]
        for i,row in enumerate(self.layout):
            if type(row) is not tuple or len(row)!=2:raise ValueError("page descriptor")
            d,cells=row
            if type(cells) is not tuple or not 1<=len(cells)<=CAP or tuple(sorted(cells))!=cells:
                raise ValueError("bounded sealed page")
            for key in cells:
                if type(key) is not tuple or len(key)!=2 or key[1]!=d or key in idx:raise ValueError("stable cell identity")
                idx[key]=i
            local=SenseMemory(tuple(r for r in self.memory.rows if (r.lexical,r.domain) in cells))
            pages.append(Compiled(local,self.width,self.seed))
        if not active<=set(idx):raise ValueError("unplaced active source address")
        theta=Compiled(SenseMemory(),self.width,self.seed).theta
        object.__setattr__(self,"pages",tuple(pages));object.__setattr__(self,"_index",MappingProxyType(idx));object.__setattr__(self,"labels",labels)
        object.__setattr__(self,"theta",theta)
        object.__setattr__(self,"pin",_pin((theta,self.memory.digest,self.reserve,self.layout,tuple(c.pin for c in pages))))
    @classmethod
    def compile(cls,memory,width,seed,reserve=False,previous=None):
        keys=sorted({(r.lexical,r.domain) for r in memory.rows});labels=tuple(sorted({r.sense for r in memory.rows}))
        if previous is not None and (type(previous) is not Stable or (previous.width,previous.seed,previous.reserve)!=(width,seed,reserve)):
            raise ValueError("foreign previous layout")
        layout=list(previous.layout) if previous is not None else []
        existed={k for _,cells in layout for k in cells};new=[k for k in keys if k not in existed]
        for domain in sorted({d for _,d in new}):
            rows=[k for k in new if k[1]==domain]
            for i in range(0,len(rows),CAP):
                for cells in provisional(memory,tuple(rows[i:i+CAP]),width,seed,labels,reserve):
                    layout.append((domain,cells))
        return cls(memory,width,seed,reserve,tuple(layout))
    def read(self,lex,domain):
        status,truth=self.memory.support(lex,domain)
        if status!="qualified":return status,None
        idx=self._index.get((lex,domain))
        if idx is None:return "unknown_sense",None
        votes=scores(self.pages[idx],lex,domain,self.labels)
        if not votes or votes[0][0]<self.width//2 or len(votes)>1 and votes[0][0]-votes[1][0]<self.width//4 or votes[0][1]!=truth:
            return "interference",None
        return "candidate_only",votes[0][1]
    def allocation(self):
        return dict(pages=len(self.pages),entries=len(self._index),
                    signal_bytes=sum(len(c.vector_blob) for c in self.pages),
                    directory_bytes=len(str(self.layout).encode()))
