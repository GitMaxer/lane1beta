"""Read-only layer-wise cancellation of independently vetted numerical components."""
import numpy as np

def peel(code,keys,*,expected_page,expected_code):
    p=code.page;direct,_=code.read_batch(keys,expected_page=expected_page,expected_code=expected_code);out=list(direct);pages={p._index[k] for k,r in zip(keys,direct) if r[0]=='interference' and k in p._index};recovered={};rounds=layers=0
    if pages:
        c=code.decode();C=c[[code._index['sense',s] for s in p.labels]];label_ix={s:i for i,s in enumerate(p.labels)}
        # Prior direct batch already calculated all requested candidates; only
        # fill missing direct scores on relevant pages (no persistent cache).
        direct_by_key=dict(zip(keys,direct));missing=sorted({k for i in pages for k in p.layout[i][1] if k not in direct_by_key})
        if missing:
            vals,_=code.read_batch(missing,expected_page=expected_page,expected_code=expected_code);direct_by_key.update(zip(missing,vals))
        for i in sorted(pages):
            _,cells=p.layout[i];residual=p.pages[i].vector.astype(np.int16).copy();bind={k:c[code._index['lexical',k[0]]]*c[code._index['domain',k[1]]] for k in cells}
            initial=[(k,direct_by_key[k][1]) for k in cells if direct_by_key[k][0]=='candidate_only'];unresolved={k for k in cells if k not in {x[0] for x in initial}}
            if initial:
                residual-=np.sum(np.stack([bind[k]*C[label_ix[s]] for k,s in initial]),axis=0,dtype=np.int16);layers+=1
            while unresolved:
                ks=sorted(unresolved);V=np.stack([residual*bind[k] for k in ks])@C.T;rounds+=len(ks);accepted=[]
                for k,v in zip(ks,V):
                    # exact top two, ties match full lexically sorted ranking.
                    ranks=sorted(zip(map(int,v),p.labels),reverse=True);score,label=ranks[0];gap=score-ranks[1][0] if len(ranks)>1 else score
                    if score<p.width//2 or gap<p.width//4:continue
                    st,t=p.memory.support(*k)
                    if st=='qualified' and t==label:accepted.append((k,label))
                if not accepted:break
                residual-=np.sum(np.stack([bind[k]*C[label_ix[s]] for k,s in accepted]),axis=0,dtype=np.int16);layers+=1
                for k,s in accepted:unresolved.remove(k);recovered[k]=('candidate_only',s)
    for i,(k,r) in enumerate(zip(keys,direct)):
        if r[0]=='interference' and k in recovered:out[i]=recovered[k]
    return tuple(out),dict(fallback_pages=len(pages),rounds=rounds,layers=layers,recovered=sum(a!=b for a,b in zip(out,direct)))
