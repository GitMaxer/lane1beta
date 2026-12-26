"""Reproduce the CPU-only 64-row, 50,257-column synthetic RF-NL benchmark.

Run from checkout: OPENBLAS_NUM_THREADS=1 python -m tools.probes.benchmark_sll_active_vocabulary
No data, native organism, checkpoint, or GPU. Timing excludes synthetic input
preparation; isolated lookup speed is not an end-to-end training speedup.
"""
import json
import time
import numpy as np
from tools.probes.sll_active_vocabulary import active_vocab_intervention,ColumnSource,_scan,_frontier_scores


def main():
    rng=np.random.default_rng(59);d,v,m=516,50257,64
    w=rng.standard_normal((d,v),dtype=np.float32);w/=np.linalg.norm(w,axis=0,keepdims=True)
    y=np.arange(m);x=w[:,y].T.astype(np.float64)
    q=rng.normal(size=x.shape);q-=np.sum(q*x,axis=1)[:,None]*x;q/=np.linalg.norm(q,axis=1,keepdims=True)
    x=.8*x+.6*q
    # Two explicitly stronger competitors for every target. Background is random.
    for j,score in ((m,.82),(2*m,.81)):
        u=rng.normal(size=x.shape);u-=np.sum(u*x,axis=1)[:,None]*x;u/=np.linalg.norm(u,axis=1,keepdims=True)
        w[:,j:j+m]=(score*x+np.sqrt(1-score**2)*u).T.astype(np.float32)
    start=time.perf_counter()
    r=active_vocab_intervention(x,w,y,.02,radius=1.5,chunk=2048,max_constraints=256,max_rounds=8)
    elapsed=time.perf_counter()-start
    keys=('status','vocabulary_columns','frontier_size','frontier_bytes','active_constraints','full_vocabulary_scans',
          'frontier_checks','minimum_delta_lower_bound','minimum_delta_upper_bound','stop_reason','rounds')
    report={k:r[k] for k in keys};report['search_seconds']=elapsed;report['synthetic_only']=True
    if r['candidate'] is not None:
        src=ColumnSource(w);patch=r['candidate'];cols=np.array(patch['column_indices']);values=patch['values']
        start=time.perf_counter();frontier=_scan(src,x,y,2048,np.array([],dtype=int),np.empty((d,0)),r['frontier_size'])
        report['one_time_frontier_build_seconds']=time.perf_counter()-start
        cached=[];full=[]
        for _ in range(3):
            start=time.perf_counter();a,b=_frontier_scores(src,x,y,frontier,cols,values);cached.append(time.perf_counter()-start)
            start=time.perf_counter();c,e=_scan(src,x,y,2048,cols,values,1);full.append(time.perf_counter()-start)
            np.testing.assert_allclose(a,c[:,0],rtol=0,atol=2e-15);np.testing.assert_array_equal(b,e[:,0])
        report.update(cached_lookup_median_seconds=float(np.median(cached)),
                      full_scan_median_seconds=float(np.median(full)),
                      isolated_lookup_speedup=float(np.median(full)/np.median(cached)),independent_worst_foil_parity=True)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
