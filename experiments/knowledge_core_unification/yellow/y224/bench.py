"""Closed batch against unmodified HKB Memory.recover (CPU, detached)."""
import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory
from .test_batch import keys,missing
from .batch import recover_many

SEEDS=(9743,9767,9781)


def timed(f, repeat):
    out=[]
    for _ in range(repeat):
        s=time.perf_counter_ns(); f(); out.append((time.perf_counter_ns()-s)/1e6)
    return statistics.median(out)


def peak(f):
    tracemalloc.start();f();_,p=tracemalloc.get_traced_memory();tracemalloc.stop();return p


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,48); k=keys(w); rng=np.random.default_rng(seed+531)
        for width in (256,512):
            m=Memory.acquire(w.body,('sense',),width=width,seed=seed)
            for n in (1,4,16,64,256):
                q=tuple(k[i] if i<len(k) else missing(k[0]) for i in rng.integers(0,len(k)+2,n))
                a=lambda:tuple(m.recover(key) for key in q)
                b=lambda:recover_many(m,q)
                ref=a();res=b();assert ref==res.rows
                # Independent check on all retrieved values, not just stock parity.
                for key,(status,f) in zip(q,res.rows,strict=True):
                    if key[5]=='not-in-memory': assert status=='missing';continue
                    assert status=='recovered' and len(f.rows)==4
                    for i,lev,p in f.rows:
                        assert lev==(i*7+1)%64
                        np.testing.assert_allclose(p,w.states[key[5]][i],atol=1e-10)
                # Independent repeats; include all validation/lookup work.
                old=timed(a,3);new=timed(b,3)
                rows.append(dict(seed=seed,width=width,n=n,actual_read=sum(x[0]=='recovered' for x in ref),
                  distinct_pages=res.decoded_pages,stock_ms=old,batch_ms=new,stock_peak=peak(a),batch_peak=peak(b),
                  integrity_checks=res.integrity_checks,memory=m.allocation()))
                print(seed,width,n,round(old,3),round(new,3),flush=True)
    return dict(scope='detached HKB exact generation batch, no native claims',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
