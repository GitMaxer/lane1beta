"""Sparse physical spill; immutable root coordinate, numeric capacity certificate."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled
from ..purple_vsa2_bounded_decision_p167.decision import SupportIndex
from ..purple_vsa2_page_density_p181.wide import Page

@dataclass(frozen=True)
class Spill:
    page:Page
    roots:tuple
    physical:tuple
    spilled:int
    certificate:bool
    @classmethod
    def compile(cls,m,seed,previous=None):
        if previous is not None and previous.page.seed!=seed:raise ValueError('scope')
        roots=list(previous.roots) if previous is not None else [];physical=list(previous.physical) if previous is not None else [];old={k for _,cells in roots for k in cells};new=sorted({(r.lexical,r.domain) for r in m.rows}-old)
        for d in sorted({b for a,b in new}):
            keys=[k for k in new if k[1]==d]
            for i in range(0,len(keys),24):
                cells=tuple(keys[i:i+24]);roots.append((d,cells));physical.append((d,cells))
        labels=tuple(sorted({r.sense for r in m.rows}));g=Compiled(SenseMemory(),256,seed);C=np.stack([g.code('sense',s) for s in labels]).astype(np.int16);matrix=C.T.astype(np.float32);ix={s:i for i,s in enumerate(labels)};support=SupportIndex(m)
        binds={k:(g.code('lexical',k[0])*g.code('domain',k[1])).astype(np.int16) for _,cells in roots for k in cells};pending=[];spilled=0
        def certify(cells):
            unresolved={k for k in cells if support.support(k)[0]=='qualified'};v=np.zeros(256,np.int16)
            for k in unresolved:v+=binds[k]*C[ix[support.support(k)[1]]]
            while unresolved:
                ks=sorted(unresolved);V=np.stack([v*binds[k] for k in ks]).astype(np.float32)@matrix
                assert np.array_equal(V,np.rint(V)) and np.max(np.abs(V))<=24*256
                n=len(labels);best=n-1-np.argmax(V[:,::-1],axis=1);top=V[np.arange(len(V)),best];second=np.partition(V,n-2,axis=1)[:,n-2] if n>1 else np.zeros(len(V));accepted=[];weak=[]
                for i,k in enumerate(ks):
                    label=labels[int(best[i])];gap=float(top[i]-second[i]);st,t=support.support(k)
                    if top[i]>=128 and gap>=64 and st=='qualified' and t==label:accepted.append((k,label))
                    else:weak.append((gap,float(top[i]),k))
                if not accepted:return min(weak)[2]
                for k,s in accepted:v-=binds[k]*C[ix[s]];unresolved.remove(k)
            return None
        def local(cells):
            nonlocal spilled
            keep=list(cells);out=[]
            while True:
                k=certify(keep)
                if k is None:return tuple(keep),out
                if len(keep)<=1:raise ValueError('singleton certificate failed')
                keep.remove(k);out.append(k);spilled+=1
        revised=[]
        for d,cells in physical:
            kept,removed=local(cells);revised.append((d,kept));pending.extend(removed)
        # Pack sparse spills across logical roots into shared domain-local overflow.
        # Overflow12 is certified too; any exceptional failure is split recursively,
        # not returned to failed parent or dropped.
        def overflow(d,keys):
            if not keys:return
            if certify(keys) is None:revised.append((d,tuple(keys)));return
            if len(keys)==1:raise ValueError('overflow singleton failed')
            n=len(keys)//2;overflow(d,keys[:n]);overflow(d,keys[n:])
        for d in sorted({b for a,b in pending}):
            keys=sorted(k for k in pending if k[1]==d)
            for i in range(0,len(keys),12):overflow(d,keys[i:i+12])
        P=Page(m,seed,256,24,tuple(revised));return cls(P,tuple(roots),tuple(revised),spilled,True)
    def root_index(self):return {k:i for i,(_,cells) in enumerate(self.roots) for k in cells}
