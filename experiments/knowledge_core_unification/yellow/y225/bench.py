import argparse,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory,values
from experiments.knowledge_core_unification.hkb.readplan import ReadPlan
from .walsh import WalshPlan,layout_arrays,gram
SEEDS=(9833,9839,9851)


def timing(f,n=5):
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
                plan=WalshPlan.compile(m,page);assert plan is not None
                A=page.design(m.seed);s,idx,off=layout_arrays(page,m.seed)
                G=gram(s,idx,off);ge=float(np.max(np.abs(G-A.T@A)))
                stock=lambda:page.unbind(m.seed)
                # Include generation check in both end-to-end page paths.
                def stock_read():
                    assert m.current() and m.content_current()
                    return stock()
                fast=lambda:plan.recover_page(m)
                exact=stock_read();status,got,method=fast();assert status=='recovered' and method=='walsh'
                e=0.;n_fields=0
                for key,f in got.items():
                    assert [(a,b) for a,b,_ in f.rows]==[(a,b) for a,b,_ in exact[key].rows]
                    e=max(e,float(np.max(np.abs(values(f)-values(exact[key])))));n_fields+=len(f.rows)
                    if key[5] in w.states:
                        for k,level,p in f.rows:np.testing.assert_allclose(p,w.states[key[5]][k],atol=1e-10)
                assert e<1e-10 and ge<5e-14
                dual_bytes=sum(ReadPlan.compile(m,slot.key).nbytes() for slot in page.slots)
                dense_gram=lambda:A.T@A
                analytic_gram=lambda:gram(s,idx,off)
                row=dict(seed=seed,width=width,page=i,slots=len(page.slots),cols=len(idx),fields=n_fields,
                    gram_error=ge,value_error=e,condition=plan.condition,method=method,
                    dense_gram_ms=timing(dense_gram),walsh_gram_ms=timing(analytic_gram),
                    compile_ms=timing(lambda:WalshPlan.compile(m,page),3),stock_ms=timing(stock_read),walsh_ms=timing(fast),
                    stock_peak=peak(stock_read),walsh_peak=peak(fast),plan_bytes=plan.nbytes(),dual_bytes=dual_bytes)
                rows.append(row)
                print(seed,width,i,len(page.slots),round(row['stock_ms'],3),round(row['walsh_ms'],3),flush=True)
    return dict(scope='detached exact integer Gram, numerical decoded equivalence, no native activation',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
