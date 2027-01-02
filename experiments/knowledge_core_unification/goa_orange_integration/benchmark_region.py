"""Independent calibration/held candidates; geometric exactness, not semantics.
Run OPENBLAS_NUM_THREADS=1 python -m goa_orange_integration.benchmark_region.
"""
import json
from time import perf_counter
from statistics import median
import numpy as np
from .region import Region, QueryRegion, SourcePin


def timed(fn, repeats=7):
    fn(); values=[]
    for _ in range(repeats):
        start=perf_counter(); result=fn(); values.append(perf_counter()-start)
    return result, median(values)*1000


def run():
    rows=[]
    for seed in (6143, 7013, 9349):
        rng=np.random.default_rng(seed)
        for dim in (8,64):
            rot,_=np.linalg.qr(rng.normal(size=(dim,dim)))
            for size in (4096,32768):
                for context in ('narrow-positive','broad-positive'):
                    cal=rng.normal(size=(1024,dim)); held=rng.normal(size=(size,dim))
                    # intentionally not a KG benchmark; different selectivity regimes
                    p=Region('chart',rot[:4],np.full(4,-(.75 if context=='narrow-positive' else 3.)),np.full(4,.75 if context=='narrow-positive' else 3.),(SourcePin('P','1'),))
                    es=[]
                    for i in range(4):
                        mat=rot[4+i:5+i]
                        es.append(Region('chart',mat,[-1.3+i*.3],[1.3-i*.3],(SourcePin(f'E{i}','1'),)))
                    query=QueryRegion(p,tuple(es))
                    kwargs={'chart':'chart','source_versions':{'P':'1', **{f'E{i}':'1' for i in range(4)}}}
                    order,cal_ms=timed(lambda:query.calibrate_order(cal,**kwargs))
                    base,base_ms=timed(lambda:query.evaluate(held,**kwargs))
                    (fixed,fixed_work),fixed_ms=timed(lambda:query.evaluate_progressive(held,**kwargs))
                    (adapt,adapt_work),adapt_ms=timed(lambda:query.evaluate_progressive(held,order=order,**kwargs))
                    assert np.array_equal(base,fixed) and np.array_equal(base,adapt)
                    regions=(p,)+tuple(es)
                    bytes_=sum(a.nbytes for r in regions for a in (r.a,r.lo,r.hi))
                    rows.append(dict(seed=seed,dim=dim,size=size,context=context,order=order,exact=int(len(held)),kept=int((base==1).sum()),refused=int((base==0).sum()),base_ms=base_ms,fixed_ms=fixed_ms,adapt_ms=adapt_ms,calibration_ms=cal_ms,break_even_vs_dense_queries=(None if base_ms<=adapt_ms else cal_ms/(base_ms-adapt_ms)),base_work=size*sum(len(r.lo) for r in regions),fixed_work=fixed_work,adapt_work=adapt_work,common_geometry_bytes=bytes_,extra_order_int64_bytes=len(order)*8,additional_hkb_reads=0))
    results=dict(caveat='Synthetic candidate geometry only; no HKB I/O or native cognition. Calibration order overhead measured separately and excluded from per-query repeat; memory includes arrays and explicit order only, not Python objects or candidate matrix.',rows=rows,exact=sum(r['exact'] for r in rows),median_adapt_work_fraction=median(r['adapt_work']/r['base_work'] for r in rows),median_fixed_work_fraction=median(r['fixed_work']/r['base_work'] for r in rows),median_adapt_speed_vs_dense=median(r['base_ms']/r['adapt_ms'] for r in rows),median_adapt_speed_vs_fixed=median(r['fixed_ms']/r['adapt_ms'] for r in rows))
    print(json.dumps(results,indent=2))

if __name__=='__main__': run()
