import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.erasure import restore
from experiments.knowledge_core_unification.hkb.superposition import values
from ..y238.affine import AffinePlan
from .erasure_update import recover
SEEDS=(11243,11251,11257)


def timing(f,n=3):
    out=[];r=None
    for _ in range(n):t=time.perf_counter_ns();r=f();out.append((time.perf_counter_ns()-t)/1e6)
    return r,statistics.median(out)


def run():
    rows=[]
    for seed in SEEDS:
        w=world(seed,48);rng=np.random.default_rng(seed+731)
        for width in (256,512):
            for mode in ('redundant','balanced','dense'):
                m=AffineMemory.acquire(w.body,('sense',),width=width,seed=seed,mode=mode)
                for i,block in enumerate(m.blocks[:2]):
                    plan=AffinePlan.compile(m,block);assert plan is not None
                    for frac in (0.,.125,.25,.375,.5):
                        for trial in range(3):
                            erased=rng.choice(width,int(width*frac),replace=False);v=block.vector.copy();v[erased]=np.nan
                            def stock():
                                assert m.current() and m.content_current();return restore(block.slots,m.seed,v)
                            a,ta=timing(stock);b,tb=timing(lambda:recover(m,block,plan,v));assert (a is None)==(b.rows is None)
                            err=None
                            if a is not None:
                                err=max(float(np.max(np.abs(values(f)-values(b.rows[k])))) for k,f in a.items());assert err<1e-9
                            rows.append(dict(seed=seed,width=width,mode=mode,block=i,fraction=frac,trial=trial,success=a is not None,method=b.method,stock_ms=ta,update_ms=tb,max_error=err,plan_bytes=plan.nbytes()))
                print(seed,width,mode,flush=True)
    return dict(scope='known-coordinate affine erasure, actual modes, candidate only, stock exact fallback',rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+'\n')
