"""GEO03 exact prepared reading; same coordinates, no approximate pruning.

Measured local geometric score kernel, not native readout or actual HKB calls.
Raw coordinate cache can be replaced by prepared fields, but caller that keeps
both will pay both payloads. Extra radial storage and prep time reported.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from .geometry import ProductChart, ContextMetric
from .benchmark import timings

VERSION='prepared-source:1'


def run_panel(seed,dims,curvatures,n=8192,queries=16):
    rng=np.random.default_rng(seed)
    chart=ProductChart(dims,curvatures)
    def points(n):
        blocks=[]
        for d in dims:
            v=rng.normal(size=(n,d)); v/=np.linalg.norm(v,axis=-1,keepdims=True)
            # Include origin and near-identical queries without leaving hemisphere.
            v*=rng.uniform(.02,1.1,size=(n,1)); blocks.append(v)
        return np.concatenate(blocks,axis=-1)
    bank=points(n); query=points(queries); query[0]=bank[0]; query[1]=0
    # An externally supplied metric is enough to isolate kernel performance.
    # No learned-result or source qualification claim from these weights.
    model=ContextMetric(chart,rng.uniform(.25,2.,size=(3,len(dims))),VERSION,('controlled-prepared-fixture',))
    ctx=rng.dirichlet(np.ones(3),size=queries)
    pre=chart.prepare(bank,source_version=VERSION)
    prep_ms=timings(lambda:chart.prepare(bank,source_version=VERSION),n=17)
    def direct(i): return model.squared_distance(query[i],bank,ctx[i],source_version=VERSION)
    def cached(i):
        q=chart.prepare(query[i],source_version=VERSION)
        return model.prepared_squared_distance(q,pre,ctx[i],source_version=VERSION)
    maxdelta=0.; exact=0; winners=0
    for i in range(queries):
        a,b=direct(i),cached(i); exact+=int(np.sum(a==b)); maxdelta=max(maxdelta,float(np.max(np.abs(a-b))))
        winners+=int(np.array_equal(np.argsort(a,kind='stable')[:32],np.argsort(b,kind='stable')[:32]))
    if maxdelta or exact!=n*queries or winners!=queries:
        raise AssertionError('prepared kernel is not bitwise exact')
    dt=[]; pt=[]
    # Alternate arm order to mitigate concurrent cloud CPU variation.
    for i in range(queries):
        order=(direct,cached) if i%2==0 else (cached,direct)
        result={fn.__name__:timings(lambda fn=fn:fn(i),n=13) for fn in order}
        dt.append(result['direct']);pt.append(result['cached'])
    dm=float(np.median(dt));pm=float(np.median(pt));
    return dict(seed=seed,dims=dims,curvatures=curvatures,candidates=n,queries=queries,exact_scores=exact,total_scores=n*queries,exact_top32=winners,max_abs_difference=maxdelta,raw_numeric_nbytes=bank.nbytes,prepared_numeric_nbytes=pre.numeric_nbytes,prep_ms=prep_ms,direct_median_ms=dm,prepared_median_ms=pm,ratio=dm/pm,break_even_reads=float(prep_ms/(dm-pm)) if dm>pm else None,direct_per_query_ms=dt,prepared_per_query_ms=pt,actual_hkb_calls=0)


def run(seeds=(27107,27109,27127,27143),widths=((24,24,16),(96,96,64)),curvatures_list=((0.,0.,0.),(-1.,1.,0.)),n=8192,queries=16):
    rows=[run_panel(seed,dims,curves,n=n,queries=queries) for seed in seeds for dims in widths for curves in curvatures_list]
    summary={}
    for dims in widths:
        for curves in curvatures_list:
            rr=[r for r in rows if r['dims']==dims and r['curvatures']==curves]
            key=f"{sum(dims)}D/{'mixed' if any(curves) else 'flat'}"
            summary[key]=dict(panels=len(rr),exact_scores=sum(r['exact_scores'] for r in rr),exact_top32=sum(r['exact_top32'] for r in rr),max_abs_difference=max(r['max_abs_difference'] for r in rr),raw_numeric_bytes=rr[0]['raw_numeric_nbytes'],prepared_numeric_bytes=rr[0]['prepared_numeric_nbytes'],mean_prep_ms=float(np.mean([r['prep_ms'] for r in rr])),median_speedup=float(np.median([r['ratio'] for r in rr])),mean_direct_ms=float(np.mean([r['direct_median_ms'] for r in rr])),mean_prepared_ms=float(np.mean([r['prepared_median_ms'] for r in rr])),faster_panels=sum(r['ratio']>1 for r in rr),median_break_even_reads=float(np.median([r['break_even_reads'] for r in rr if r['break_even_reads'] is not None])) if any(r['break_even_reads'] is not None for r in rr) else None)
    return dict(scope='Detached exact prepared score; no HKB/native, no approximation; query prep included in reading, candidate prep measured separately.',rows=rows,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO03_PREPARED_RESULTS.json'));p.add_argument('--quick',action='store_true');a=p.parse_args()
    r=run(seeds=(27107,) if a.quick else (27107,27109,27127,27143),n=2048 if a.quick else 8192,queries=4 if a.quick else 16)
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(json.dumps(r['summary'],indent=2))
