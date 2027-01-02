"""Actual source local descriptor workspace diagnostic (tracemalloc, not RSS)."""
from pathlib import Path
import argparse,json,time,tracemalloc
import numpy as np
from .benchmark_local_topology import load_mhealth,MHEALTH_SHA
from .local_persistent_topology import sample_raw,sample_delay,persistent_h0_h1,signature
from .local_topology_features import _spectral,_moments,_euclidean,MODES


def descriptor(mode,x):
    m=np.linalg.norm(x,axis=1)
    if mode=='fourier':return _spectral(m)[0]
    if mode=='covariance_moments':return _moments(x,m)
    if mode=='persistent_raw':c=sample_raw(x)
    elif mode=='persistent_delay_fixed':c=sample_delay(m,10)
    else:c=sample_delay(m,_spectral(m)[1])
    if mode=='euclidean_delay':return _euclidean(c)
    p=persistent_h0_h1(c);return {6:signature(p,6),14:signature(p,14)}


def run(path):
    rows,_=load_mhealth(path,cap=1);selected=[r for r in rows if r.actor in (1,10) and r.activity in (1,4,9)];out=[]
    for r in selected:
        for sensor in range(3):
            x=np.array(r.acceleration[:,sensor,:],copy=True)
            for mode in MODES:
                descriptor(mode,x) # warm
                tracemalloc.start()
                try:
                    v=descriptor(mode,x);current,peak=tracemalloc.get_traced_memory()
                finally:tracemalloc.stop()
                times=[]
                for _ in range(3):
                    t=time.perf_counter();u=descriptor(mode,x);times.append(1000*(time.perf_counter()-t))
                for w in (6,14):np.testing.assert_array_equal(v[w],u[w])
                out.append(dict(actor=r.actor,activity=r.activity,sensor=sensor,source_id=r.source_id,mode=mode,traced_peak_bytes=peak,traced_current_bytes=current,input_acceleration_numeric_bytes=x.nbytes,output_numeric_bytes=sum(z.nbytes for z in v.values()),median_cpu_ms=float(np.median(times))))
    summary={m:dict(cases=len([r for r in out if r['mode']==m]),median_traced_peak_bytes=float(np.median([r['traced_peak_bytes'] for r in out if r['mode']==m])),max_traced_peak_bytes=max(r['traced_peak_bytes'] for r in out if r['mode']==m),median_cpu_ms=float(np.median([r['median_cpu_ms'] for r in out if r['mode']==m]))) for m in MODES}
    return dict(scope='Detached acceleration descriptor per-sensor local Python+NumPy tracemalloc peak (not RSS); CPU timed independently without tracing, no medical/ HKB/native use.',source_sha256=MHEALTH_SHA,rows=out,summary=summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,default=Path(__file__).with_name('GEO14_WORKSPACE_RESULTS.json'));a=p.parse_args();d=run(a.mhealth);a.output.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
