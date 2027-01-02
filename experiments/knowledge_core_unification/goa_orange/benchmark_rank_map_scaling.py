"""Matched low-rank map arithmetic only: 12/64/256/512D, no native claim."""
import json
from statistics import median
from time import perf_counter

import numpy as np
from .reduced_rank_interspace import RankMap


def case(d,k,n,seed=881):
    rng=np.random.default_rng(seed+d+k+n)
    P=rng.normal(size=(d,k))/np.sqrt(d)
    Q=np.linalg.qr(rng.normal(size=(d,k)))[0].T
    t=rng.normal(size=d)
    m=RankMap(P,Q,t,"ridge",k,0.)
    dense=m.P@m.Q
    X=rng.normal(size=(n,d))
    def low():
        return (X@m.P)@m.Q+m.origin
    def full():
        return X@dense+m.origin
    a,b=low(),full()
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)
    assert a.shape==(n,d)
    # Both kernels receive the same prevalidated finite input and allocate
    # same full output shape. Timing excludes fit, validation and source IO.
    for _ in range(10):
        low();full()
    samples={"low":[],"dense":[]}
    repeats=160 if d<256 else 100
    for i in range(repeats):
        order=("low","dense")if i%2 else ("dense","low")
        for kind in order:
            t0=perf_counter()
            _=(low if kind=="low"else full)()
            samples[kind].append(perf_counter()-t0)
    l,h=median(samples["low"]),median(samples["dense"])
    return dict(width=d,rank=k,batch=n,low_bytes=m.map_bytes,dense_bytes=dense.nbytes+m.origin.nbytes,
                max_abs_error=float(np.max(np.abs(a-b))),low_us=1e6*l,dense_us=1e6*h,
                speedup=h/l,repeats=repeats,unknown_target_rank=m.unknown_target_rank)


if __name__=="__main__":
    rows=[case(d,k,n)for d in (12,64,256,512)for k in ((2,3)if d==12 else (4,8,16))for n in (1,16,128)]
    print(json.dumps(dict(version="goa.rank-map.arithmetic.v1",rows=rows),
                     sort_keys=True,indent=2,allow_nan=False))
