import argparse,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory,values
from ..y225.walsh import WalshPlan,layout_arrays,gram
from ..y226.compact import CompactPlan
from .exact_gram import GramPlan
SEEDS=(9973,10007,10009)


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
                f64=WalshPlan.compile(m,page);f16=CompactPlan.compile(m,page,'half');ref=page.unbind(m.seed)
                base=lambda:f64.recover_page(m);half=lambda:f16.recover_page(m)
                def stock():
                    assert m.current() and m.content_current();return page.unbind(m.seed)
                old=timing(stock);full=timing(base);hp=timing(half)
                sign,idx,off=layout_arrays(page,m.seed);G=gram(sign,idx,off)
                for mode in ('triangle','xor'):
                    p=GramPlan.compile(m,page,mode);assert p is not None
                    assert np.array_equal(p.reconstruct(idx,off,width),G)
                    read=lambda:p.recover_page(m)
                    status,got,method=read();assert status=='recovered' and method==mode
                    e=0.;nf=0
                    for key,f in got.items():
                        assert [(i,l) for i,l,_ in f.rows]==[(i,l) for i,l,_ in ref[key].rows]
                        e=max(e,float(np.max(np.abs(values(f)-values(ref[key])))));nf+=len(f.rows)
                        if key[5] in w.states:
                            for j,lev,q in f.rows:np.testing.assert_allclose(q,w.states[key[5]][j],atol=1e-10)
                    assert e<1e-10
                    row=dict(seed=seed,width=width,page=i,mode=mode,method=method,fields=nf,value_error=e,
                         bytes=p.nbytes(),fp64_bytes=f64.nbytes(),fp16_bytes=f16.nbytes(),raw_bytes=p.raw_bytes,
                         dtype=p.dtype,codec=p.codec,compile_ms=timing(lambda:GramPlan.compile(m,page,mode)),
                         reconstruct_ms=timing(lambda:p.reconstruct(idx,off,width)),read_ms=timing(read),fp64_ms=full,fp16_ms=hp,stock_ms=old,peak_bytes=peak(read),backing_memory=m.allocation())
                    rows.append(row)
                    print(seed,width,i,mode,p.nbytes(),round(row['read_ms'],3),flush=True)
    return dict(scope='lossless exact layout-count storage; measured real HKB pages and stock SVD parity, no native activation',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
