"""Global scheduling of local immutable-page numeric peel layers."""
import numpy as np
from ..purple_vsa2_context_sense_p124.sense import _pin
from dataclasses import dataclass

def global_peel(code,keys,*,expected_page,expected_code):
    p=code.page;direct,_=code.read_batch(keys,expected_page=expected_page,expected_code=expected_code);out=list(direct);pages={p._index[k] for k,r in zip(keys,direct) if r[0]=='interference' and k in p._index};recovered={};rounds=layers=0
    if pages:
        c=code.decode();C=c[[code._index['sense',s] for s in p.labels]];matrix=C.T.astype(np.float32);label_ix={s:i for i,s in enumerate(p.labels)}
        direct_by_key=dict(zip(keys,direct));missing=sorted({k for i in pages for k in p.layout[i][1] if k not in direct_by_key})
        if missing:
            vals,_=code.read_batch(missing,expected_page=expected_page,expected_code=expected_code);direct_by_key.update(zip(missing,vals))
        residual={};bind={};unresolved=set()
        for i in sorted(pages):
            _,cells=p.layout[i];z=p.pages[i].vector.astype(np.int16).copy()
            for k in cells:
                bind[k]=c[code._index['lexical',k[0]]]*c[code._index['domain',k[1]]]
                st,s=direct_by_key[k]
                if st=='candidate_only':z-=bind[k]*C[label_ix[s]]
                elif st=='interference':unresolved.add(k)
            if np.max(np.abs(z))>p.cap:raise ValueError('residual exactness bound')
            residual[i]=z
        while unresolved:
            work=sorted(unresolved);accepted=[];rounds+=len(work)
            for off in range(0,len(work),128):
                ks=work[off:off+128];X=np.stack([residual[p._index[k]]*bind[k] for k in ks]).astype(np.float32);v=X@matrix
                if not np.isfinite(v).all() or np.max(np.abs(v))>p.cap*p.width or not np.array_equal(v,np.rint(v)):raise ValueError('bounded integer score')
                n=len(p.labels);best=n-1-np.argmax(v[:,::-1],axis=1);top=v[np.arange(len(v)),best];second=np.partition(v,n-2,axis=1)[:,n-2] if n>1 else None
                for i,k in enumerate(ks):
                    label=p.labels[int(best[i])]
                    if top[i]<p.width//2 or second is not None and top[i]-second[i]<p.width//4:continue
                    st,t=code._support.support(k)
                    if st=='qualified' and t==label:accepted.append((k,label))
            if not accepted:break
            layers+=1
            for k,label in accepted:
                residual[p._index[k]]-=bind[k]*C[label_ix[label]];unresolved.remove(k);recovered[k]=('candidate_only',label)
            if any(np.max(np.abs(z))>p.cap for z in residual.values()):raise ValueError('residual bound after layer')
    for i,(k,r) in enumerate(zip(keys,direct)):
        if r[0]=='interference' and k in recovered:out[i]=recovered[k]
    return tuple(out),dict(fallback_pages=len(pages),rounds=rounds,layers=layers,recovered=sum(a!=b for a,b in zip(out,direct)))
@dataclass(frozen=True)
class GlobalCode:
    base:object
    @property
    def page(self):return self.base.page
    @property
    def pin(self):return _pin(('P181',self.base.pin,'global-layers'))
    def read_batch(self,keys,*,expected_page,expected_code):
        if expected_code!=self.pin:raise ValueError('stale global peel algorithm')
        return global_peel(self.base,keys,expected_page=expected_page,expected_code=self.base.pin)
