"""Domain-local adaptive pages retaining global sense label competition."""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin

CAP=8

def _bits(lex):
    return "".join(f"{b:08b}" for b in sha256(lex.encode()).digest())

def split(rows,prefix=""):
    if len(rows)<=CAP:return [(prefix,tuple(rows))]
    if len(prefix)>=256:raise ValueError("unresolved lexical hash collision")
    groups=([r for r in rows if _bits(r[0])[len(prefix)]=="0"],
            [r for r in rows if _bits(r[0])[len(prefix)]=="1"])
    return [x for i,g in enumerate(groups) if g for x in split(g,prefix+str(i))]

@dataclass(frozen=True)
class Paged:
    memory:SenseMemory
    width:int
    seed:int
    pages:tuple=field(init=False,repr=False)
    directory:tuple=field(init=False,repr=False)
    labels:tuple=field(init=False)
    theta:str=field(init=False)
    pin:str=field(init=False)
    def __post_init__(self):
        if type(self.memory) is not SenseMemory or self.width not in (256,512):raise ValueError("typed sense memory")
        keys=sorted({(r.lexical,r.domain) for r in self.memory.rows})
        pages=[];idx=[];theta=None
        for domain in sorted({d for _,d in keys}):
            for prefix,cells in split([k for k in keys if k[1]==domain]):
                local=SenseMemory(tuple(r for r in self.memory.rows if (r.lexical,r.domain) in cells))
                code=Compiled(local,self.width,self.seed);theta=code.theta
                i=len(pages);pages.append((domain,prefix,code))
                idx.extend((lex,dom,i) for lex,dom in cells)
        labels=tuple(sorted({r.sense for r in self.memory.rows}))
        if theta is None:theta=Compiled(SenseMemory(),self.width,self.seed).theta
        object.__setattr__(self,"pages",tuple(pages));object.__setattr__(self,"directory",tuple(sorted(idx)))
        object.__setattr__(self,"labels",labels);object.__setattr__(self,"theta",theta)
        object.__setattr__(self,"pin",_pin((theta,self.memory.digest,tuple((d,p,c.pin) for d,p,c in pages),self.directory)))
    def read(self,lex,domain):
        status,truth=self.memory.support(lex,domain)
        if status!="qualified":return status,None
        idx=next((i for a,b,i in self.directory if (a,b)==(lex,domain)),None)
        if idx is None:return "unknown_sense",None
        C=self.pages[idx][2]
        z=C.vector*C.code("lexical",lex)*C.code("domain",domain)
        scores=sorted(((int(z.astype(np.int64)@C.code("sense",s).astype(np.int64)),s) for s in self.labels),reverse=True)
        if not scores or scores[0][0]<self.width//2 or len(scores)>1 and scores[0][0]-scores[1][0]<self.width//4:
            return "interference",None
        if scores[0][1]!=truth:return "interference",None
        return "candidate_only",scores[0][1]
    def allocation(self):
        return dict(pages=len(self.pages),entries=len(self.directory),
                    signal_bytes=sum(len(c.vector_blob) for _,_,c in self.pages),
                    directory_bytes=len(str(self.directory).encode()))
