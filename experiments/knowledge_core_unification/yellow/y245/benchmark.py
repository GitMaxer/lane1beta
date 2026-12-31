"""Fresh matched source removal panels. Data are synthetic, real M code."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from .influence import DeletionPlan
from .test_influence import setup,projected_reference

def run():
    out=[]
    for seed in (21121,21129,21139):
        for width in (256,512):
            for n in (32,128,384):
                m,q=setup(seed,width,n);path=('A','B','A','A','B','B','A','B')
                start=perf_counter();p=DeletionPlan.compile(m,'c',('A','B'));compile_ms=(perf_counter()-start)*1e3
                fast=[];slow=[]
                for _ in range(3):
                    t=perf_counter();actual=p.sensitivity(q,path);fast.append((perf_counter()-t)*1e3)
                    t=perf_counter();expected=projected_reference(m,q,path,p);slow.append((perf_counter()-t)*1e3)
                    np.testing.assert_allclose(actual,expected,rtol=1e-8,atol=2e-13)
                # Source-specific instability, not direction to revoke or factual confidence.
                out.append(dict(seed=seed,width=width,n_per_role=n,queries=len(q),path=path,
                    source_count=len(p.sources),comparison_count=actual.size,
                    max_abs_delta=float(np.max(np.abs(actual-expected))),
                    max_shift=float(actual.max()),median_shift=float(np.median(actual)),
                    compile_ms=compile_ms,plan_numeric_bytes=p.variants.nbytes,
                    warm_ms=median(fast),refit_ms=median(slow),
                    warm_speedup=median(slow)/median(fast),
                    first_speedup=median(slow)/(median(fast)+compile_ms)))
                print(seed,width,n,out[-1]['warm_speedup'],flush=True)
    return dict(method='source-deletion counterfactual, synthetic current residual M, no authority',panels=out)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
