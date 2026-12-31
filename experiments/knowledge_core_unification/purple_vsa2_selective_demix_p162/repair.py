"""Selective repair of numerically refused requested addresses."""
import numpy as np
from ..purple_vsa2_packed_global_p147.packed import Codes

def repair(code,keys,*,expected_page,expected_code):
    p=code.page;direct,_=code.read_batch(keys,expected_page=expected_page,expected_code=expected_code);out=list(direct)
    pages={p._index[k] for k,r in zip(keys,direct) if r[0]=='interference' and k in p._index};recovered={};rounds=0;blocked=0
    if pages:
        c=code.decode();C=c[[code._index['sense',s] for s in p.labels]];label_ix={s:i for i,s in enumerate(p.labels)}
        for i in sorted(pages):
            _,cells=p.layout[i];residual=p.pages[i].vector.astype(np.int16).copy();bind={k:c[code._index['lexical',k[0]]]*c[code._index['domain',k[1]]] for k in cells};unresolved=set(cells)
            while unresolved:
                ks=sorted(unresolved);V=np.stack([residual*bind[k] for k in ks])@C.T;rounds+=len(ks);candidates=[]
                for k,v in zip(ks,V):
                    ranks=sorted(zip(map(int,v),p.labels),reverse=True);score,label=ranks[0];gap=score-ranks[1][0] if len(ranks)>1 else score
                    if score<p.width//2 or gap<p.width//4:continue
                    st,t=p.memory.support(*k)
                    if st!='qualified' or t!=label:blocked+=1;continue
                    candidates.append((gap,score,k,label))
                if not candidates:break
                _,_,k,label=max(candidates);recovered[k]=('candidate_only',label);unresolved.remove(k);residual-=bind[k]*C[label_ix[label]]
    for i,(k,r) in enumerate(zip(keys,direct)):
        if r[0]=='interference' and k in recovered:out[i]=recovered[k]
    return tuple(out),dict(fallback_pages=len(pages),rounds=rounds,blocked=blocked,recovered=sum(a!=b for a,b in zip(out,direct)))
