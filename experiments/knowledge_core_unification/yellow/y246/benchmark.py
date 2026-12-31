import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from ..y245.test_influence import setup,projected_reference
from ..y245.influence import DeletionPlan
from .compact import Compact

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    out=[]
    for seed in (21151,21153,21157):
        for width in (256,512):
            for n in (32,128,384):
                m,q=setup(seed,width,n);path=('A','B')*8
                p,pt=timed(lambda:DeletionPlan.compile(m,'c',('A','B')))
                c,ct=timed(lambda:Compact.compile(m,'c',('A','B')))
                assert c.valid==p.valid and c.sources==p.sources
                baseline=projected_reference(m,q,path,p);a=[];b=[];err=0.
                for i in range(5):
                    if i%2:
                        x,tx=timed(lambda:p.sensitivity(q,path));y,ty=timed(lambda:c.sensitivity(q,path))
                    else:
                        y,ty=timed(lambda:c.sensitivity(q,path));x,tx=timed(lambda:p.sensitivity(q,path))
                    np.testing.assert_allclose(y,baseline,atol=2e-13,rtol=1e-8)
                    np.testing.assert_allclose(x,y,atol=2e-13,rtol=1e-8)
                    err=max(err,float(np.max(np.abs(y-baseline))));a.append(tx);b.append(ty)
                out.append(dict(seed=seed,width=width,n=n,source_count=len(c.sources),comparisons=y.size,
                    matrix_bytes=p.variants.nbytes,factor_bytes=c.left.nbytes+c.right.nbytes,
                    exact_rank_checks=c.exact_rank_checks,compile_matrix_ms=pt,compile_factor_ms=ct,
                    matrix_ms=median(a),factor_ms=median(b),max_abs_delta=err))
                print(seed,width,n,pt/ct,median(a)/median(b),flush=True)
    return dict(scope='detached M source deletion risk; no admission',panels=out)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
