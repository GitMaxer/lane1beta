"""CPU-only synthetic capacity/redundancy benchmark, no runtime hooks."""
import json,time
import numpy as np
from .affine_capacity import AffineMemory
from .bound_world import world
from .superposition import Memory,Page,values,_probe,_build
from .joint import factual
from .erasure import restore,TANGENT

def capacity(n,width,seed=9491):
    w=world(seed,n)
    t=time.perf_counter();stock=Memory.acquire(w.body,('sense',),width=width,seed=seed);stock_ms=1000*(time.perf_counter()-t)
    items=[(s,factual(w.body,_probe(s.key)).paired) for p in stock.pages for s in p.slots]
    truth={s.key:f for s,f in items};groups=[];group=[];used=0
    for item in items:
        cost=4*item[0].mask.bit_count()
        if group and used+cost>width*3//4:groups.append(group);group=[];used=0
        group.append(item);used+=cost
    if group:groups.append(group)
    t=time.perf_counter();greedy=[p for g in groups for p in _build(g,width,seed,{})];greedy_ms=1000*(time.perf_counter()-t)
    rows={'stock_recursive':stock.allocation()|{'build_ms':stock_ms},'stock_greedy':{'pages':len(greedy),'payload':sum(len(p.signal) for p in greedy),'build_ms_excluding_fact_reads':greedy_ms}}
    for mode in ('redundant','balanced','dense'):
        t=time.perf_counter();a=AffineMemory.acquire(w.body,('sense',),width=width,seed=seed,mode=mode);build_ms=1000*(time.perf_counter()-t)
        t=time.perf_counter();err=0.
        for p in a.blocks:
            x=p.decode(a.seed);assert x is not None
            for s in p.slots:err=max(err,float(np.max(abs(values(x[s.key])-values(truth[s.key])))))
        rows[mode]=a.allocation()|{'build_ms':build_ms,'decode_ms':1000*(time.perf_counter()-t),'max_error':err}
        assert err<1e-8
    return {'n':n,'width':width,'modes':rows}

def erasure_sweep(width):
    caps=[i*(width//256) for i in range(12,17)]
    rates={c:[0,0,0,0] for c in caps};conds={c:[] for c in caps}
    for seed in (9491,9497,9511,9551,9557,9563):
        w=world(seed,max(caps));m=Memory.acquire(w.body,('sense',),width=width,seed=seed)
        items=[(s,factual(w.body,_probe(s.key)).paired) for p in m.pages for s in p.slots]
        pages={}
        for count in caps:
            selected=items[:count];signal=sum(s.columns(width,seed)@values(f) for s,f in selected)
            page=Page(tuple(s for s,_ in selected),signal.astype('<f8').tobytes())
            truth={s.key:f for s,f in selected}
            matrix=page.design(seed).reshape(width,-1,4)
            conds[count].append(float(np.linalg.cond((matrix@TANGENT).reshape(width,-1))))
            assert restore(page.slots,seed,page.vector) is not None
            pages[count]=(page,truth)
        rng=np.random.default_rng(seed+width)
        for f in (1,2,3,4):
            for _ in range(4):
                idx=rng.choice(width,width*f//8,replace=False)
                for c,(p,truth) in pages.items():
                    x=p.vector.copy();x[idx]=np.nan;out=restore(p.slots,seed,x)
                    if out is not None:
                        assert all(np.max(abs(values(out[k])-values(v)))<1e-8 for k,v in truth.items())
                        rates[c][f-1]+=1
    return {'width':width,'trials_per_rate':24,'rates':[.125,.25,.375,.5],'caps':{c:{'recovered':rates[c],'max_clean_cond':max(conds[c])} for c in caps}}

def run():
    return {'capacity':[capacity(n,w) for n in (192,256,768) for w in (256,512)],'erasures':[erasure_sweep(w) for w in (256,512)]}

if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
