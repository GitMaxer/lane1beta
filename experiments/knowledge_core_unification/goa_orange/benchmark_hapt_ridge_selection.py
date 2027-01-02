"""Exact scalar-vs-batched FIT-only ridge selection on empirical HAPT panels."""
import argparse,json
from statistics import median
from time import perf_counter
from pathlib import Path

import numpy as np

from .benchmark_cross_space import select_fit_only_ridge
from .benchmark_hapt_cross_space import records,fold,xy,EDGES,SEEDS,path_for
from .ridge_selection import select_batched


def run(path):
    data,users=records(path);rows=[]
    for seed in SEEDS:
        fit,_,_=fold(users,seed)
        cases=[]
        for edge in EDGES:
            X,Y=xy(data,fit,(edge,))
            cases.append(("local",edge,X,Y))
            shuffled=np.random.default_rng(seed+100*edge).permutation(len(Y))
            cases.append(("shuffled",edge,X,Y[shuffled]))
            cases.append(("other_edges_global",edge,*xy(data,fit,tuple(k for k in EDGES if k!=edge))))
            first,second=path_for(edge)
            p0,_=xy(data,fit,(first,));_,p1=xy(data,fit,(second,))
            cases.append(("endpoint",edge,p0,p1))
            sh=np.random.default_rng(seed+300*edge).permutation(len(p1))
            cases.append(("endpoint_shuffled",edge,p0,p1[sh]))
        cases.append(("global",None,*xy(data,fit,tuple(EDGES))))
        for i,(name,edge,X,Y) in enumerate(cases):
            timings={"scalar":[],"batched":[]}
            # Alternate execution order, three repeats, no held/CAL data.
            for repeat in range(3):
                order=("scalar","batched") if (seed+i+repeat)%2 else ("batched","scalar")
                for kind in order:
                    t0=perf_counter()
                    if kind=="scalar":
                        old,f=select_fit_only_ridge(X,Y)
                    else:
                        new=select_batched(X,Y)
                    timings[kind].append(perf_counter()-t0)
                assert f==new.fraction
                np.testing.assert_array_equal(old,new.matrix)
            rows.append(dict(seed=seed,kind=name,edge=edge,n=len(X),d=X.shape[1],
                             fraction=f,exact_matrix=True,fallback=new.fallback,
                             logical_workspace_bytes=new.logical_workspace_bytes,
                             scalar_median_s=median(timings["scalar"]),
                             batched_median_s=median(timings["batched"])))
    groups=[]
    for name in sorted({r["kind"]for r in rows}):
        rr=[r for r in rows if r["kind"]==name]
        groups.append(dict(kind=name,panels=len(rr),exact=sum(r["exact_matrix"]for r in rr),
            fallbacks=sum(r["fallback"]for r in rr),
            scalar_median_ms=1000*median(r["scalar_median_s"]for r in rr),
            batched_median_ms=1000*median(r["batched_median_s"]for r in rr),
            speedup_median=median(r["scalar_median_s"]/r["batched_median_s"]for r in rr),
            max_workspace_bytes=max(r["logical_workspace_bytes"]for r in rr)))
    return dict(version="goa.hapt-ridge-selection.v1",rows=rows,groups=groups)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hapt",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.hapt),sort_keys=True,indent=2,allow_nan=False))
