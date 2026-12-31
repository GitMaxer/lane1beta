import argparse,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory,values
from ..y225.walsh import WalshPlan
from .compact import CompactPlan
SEEDS=(9907,9923,9931)


def timing(f,n=3):
    out=[]
    for _ in range(n):
        start=time.perf_counter_ns();f();out.append((time.perf_counter_ns()-start)/1e6)
    return statistics.median(out)


def peak(f):
    tracemalloc.start();f();_,x=tracemalloc.get_traced_memory();tracemalloc.stop();return x


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,48)
        for width in (256,512):
            m=Memory.acquire(w.body,('sense',),width=width,seed=seed)
            for i,page in enumerate(m.pages):
                fp64=WalshPlan.compile(m,page);ref=page.unbind(m.seed)
                base=lambda:fp64.recover_page(m)
                def stock():
                    assert m.current() and m.content_current();return page.unbind(m.seed)
                base_t=timing(base);stock_t=timing(stock)
                for mode in ('half','single','cg'):
                    p=CompactPlan.compile(m,page,mode);assert p is not None
                    read=lambda:p.recover_page(m)
                    status,got,method,steps,err=read();assert status=='recovered'
                    e=0.;nf=0
                    for key,f in got.items():
                        assert [(i,l) for i,l,_ in f.rows]==[(i,l) for i,l,_ in ref[key].rows]
                        e=max(e,float(np.max(np.abs(values(f)-values(ref[key])))));nf+=len(f.rows)
                        if key[5] in w.states:
                            for j,lev,q in f.rows:np.testing.assert_allclose(q,w.states[key[5]][j],atol=1e-10)
                    assert e<1e-10
                    row=dict(seed=seed,width=width,page=i,mode=mode,method=method,steps=steps,fields=nf,
                         value_error=e,residual_estimate=err if err is not None and np.isfinite(err) else None,
                         bytes=p.nbytes(),fp64_bytes=fp64.nbytes(),backing_memory=m.allocation(),
                         compile_ms=timing(lambda:CompactPlan.compile(m,page,mode)),
                         read_ms=timing(read),fp64_ms=base_t,stock_ms=stock_t,peak_bytes=peak(read))
                    rows.append(row)
                    print(seed,width,i,mode,method,steps,round(row['read_ms'],3),flush=True)
    return dict(scope='detached actual HKB page inverse, FP64 residual refinement and matrix-free CG; no native claim',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
