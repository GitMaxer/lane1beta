import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import values
from .affine import AffinePlan,batch
SEEDS=(11119,11131,11149)


def timing(f,n=3):
    out=[]
    for _ in range(n):
        start=time.perf_counter_ns();f();out.append((time.perf_counter_ns()-start)/1e6)
    return statistics.median(out)


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,48);rng=np.random.default_rng(seed+731)
        for width in (256,512):
            for mode in ('redundant','balanced','dense'):
                m=AffineMemory.acquire(w.body,('sense',),width=width,seed=seed,mode=mode);keys=tuple(s.key for b in m.blocks for s in b.slots)
                t=time.perf_counter_ns();p=tuple(AffinePlan.compile(m,b) for b in m.blocks);compile=(time.perf_counter_ns()-t)/1e6;assert all(a is not None for a in p)
                for n in (1,8,64):
                    q=tuple(keys[i] for i in rng.integers(0,len(keys),n));stock=lambda:tuple(m.recover(k) for k in q);exact=lambda:batch(m,(None,)*len(p),q);fast=lambda:batch(m,p,q)
                    ref=stock();a=exact();b=fast();e=0.
                    for (st,f),(ss,g),(sv,h) in zip(ref,a.rows,b.rows,strict=True):
                        assert st==ss==sv=='recovered' and f==g
                        assert [(i,l) for i,l,_ in f.rows]==[(i,l) for i,l,_ in h.rows]
                        e=max(e,float(np.max(np.abs(values(f)-values(h)))))
                    assert e<1e-10
                    rows.append(dict(seed=seed,width=width,mode=mode,n=n,decoded=b.decoded,planned=b.planned,exact_fallback=b.exact,witnesses=b.witnesses,value_error=e,stock_ms=timing(stock),batch_svd_ms=timing(exact),batch_plan_ms=timing(fast),compile_ms=compile,plan_bytes=sum(x.nbytes() for x in p),memory=m.allocation()))
                    print(seed,width,mode,n,b.planned,b.witnesses,round(rows[-1]['stock_ms'],2),round(rows[-1]['batch_plan_ms'],2),flush=True)
    return dict(scope='Wave15B actual affine codec under independent witness verification; no erasure/native claims',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
