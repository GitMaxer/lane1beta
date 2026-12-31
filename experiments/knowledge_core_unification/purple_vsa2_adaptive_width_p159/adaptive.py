"""Per-page physical representation width, stable sealed logical addresses."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable

def matrix(seed,width,labels):
    g=Compiled(SenseMemory(),width,seed);return np.stack([g.code('sense',s) for s in labels]).astype(np.int16).T

def score(page,k,labels,book):
    z=page.vector.astype(np.int16)*page.code('lexical',k[0]).astype(np.int16)*page.code('domain',k[1]).astype(np.int16)
    v=z@book;return sorted(zip(map(int,v),labels),reverse=True)
def decide(r,width,truth,reserve=False):
    t,g=(.75,.5) if reserve else (.5,.25)
    return bool(r and r[0][1]==truth and r[0][0]>=t*width and (len(r)==1 or r[0][0]-r[1][0]>=g*width))
@dataclass(frozen=True)
class Adaptive:
    memory:SenseMemory
    seed:int
    layout:tuple
    pages:tuple
    widths:tuple
    labels:tuple
    @classmethod
    def compile(cls,m,seed,layout,previous=None):
        if previous is not None and (previous.seed!=seed or layout[:len(previous.layout)]!=previous.layout):raise ValueError('stable layout')
        labels=tuple(sorted({r.sense for r in m.rows}));books={w:matrix(seed,w,labels) for w in (256,512)};out=[];widths=[]
        for i,(_,cells) in enumerate(layout):
            local=SenseMemory(tuple(r for r in m.rows if (r.lexical,r.domain) in cells));w=previous.widths[i] if previous is not None and i<len(previous.widths) else 256
            P=Compiled(local,w,seed)
            if w==256 and any(not decide(score(P,k,labels,books[w]),w,t,True) for k in cells for st,t in [m.support(*k)] if st=='qualified'):
                w=512;P=Compiled(local,w,seed)
            out.append(P);widths.append(w)
        return cls(m,seed,layout,tuple(out),tuple(widths),labels)
    def evaluate(self):
        books={w:matrix(self.seed,w,self.labels) for w in set(self.widths)};out={}
        for (_,cells),p,w in zip(self.layout,self.pages,self.widths):
            for k in cells:
                st,t=self.memory.support(*k)
                out[k]=decide(score(p,k,self.labels,books[w]),w,t) if st=='qualified' else False
        return out
    def allocation(self):
        return allocation(self.layout,self.widths,self.labels)

def allocation(layout,widths,labels):
    code=0
    for w in set(widths):
        keys={k for (_,cells),wid in zip(layout,widths) if wid==w for k in cells}
        code+=(len(labels)+len({a for a,b in keys})+len({b for a,b in keys}))*w//8
    signal=sum(4*w for w in widths)
    return dict(signal_bytes=signal,packed_code_bytes=code,total=signal+code)
def fixed_eval(P):
    book=matrix(P.seed,P.width,P.labels);out={}
    for (_,cells),p in zip(P.layout,P.pages):
        for k in cells:
            st,t=P.memory.support(*k);out[k]=decide(score(p,k,P.labels,book),P.width,t) if st=='qualified' else False
    return out
