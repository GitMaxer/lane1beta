"""Read-only joint full-vocabulary demixing, support used only as veto."""
from dataclasses import dataclass
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import SenseMemory,Compiled,_pin
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable

def demix(P,strict):
    g=Compiled(SenseMemory(),P.width,P.seed);w=P.width;labels=P.labels
    C=np.stack([g.code('sense',s) for s in labels]).astype(np.int16);idx={s:i for i,s in enumerate(labels)};out={};rounds=0;decoded=0;blocked=0;remnants=[]
    for (_,keys),page in zip(P.layout,P.pages):
        residual=page.vector.astype(np.int16).copy();bind={k:(g.code('lexical',k[0])*g.code('domain',k[1])).astype(np.int16) for k in keys};unresolved=set(keys)
        while unresolved:
            # Score against ALL labels. No truth label used for ranking.
            ks=sorted(unresolved);V=np.stack([residual*bind[k] for k in ks])@C.T;rounds+=len(ks);candidates=[]
            for k,v in zip(ks,V):
                ranked=sorted(zip(map(int,v),labels),reverse=True);score,label=ranked[0];gap=score-ranked[1][0] if len(ranked)>1 else score
                t,m=(.75,.5) if strict else (.5,.25)
                if score<t*w or gap<m*w:continue
                st,truth=P.memory.support(*k)
                if st!='qualified' or truth!=label:blocked+=1;continue
                candidates.append((gap,score,k,label))
            if not candidates:break
            _,_,k,label=max(candidates);out[k]=('candidate_only',label);unresolved.remove(k);residual-=bind[k]*C[idx[label]];decoded+=1
        for k in unresolved:
            st,_=P.memory.support(*k);out[k]=(st,None) if st!='qualified' else ('interference',None)
        remnants.append(int(np.abs(residual).sum()))
    return out,dict(scored_key_rounds=rounds,decoded=decoded,blocked=blocked,residual_l1=sum(remnants))
@dataclass(frozen=True)
class Transient:
    page:Stable
    results:dict
    strict:bool
    @property
    def memory(self):return self.page.memory
    @property
    def theta(self):return self.page.theta
    @property
    def pin(self):return _pin(('P161',self.page.pin,self.strict))
    def read(self,lex,d):
        st,_=self.memory.support(lex,d)
        if st!='qualified':return st,None
        return self.results.get((lex,d),('unknown_sense',None))
