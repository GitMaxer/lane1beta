"""M234 compare low-rank chart candidate certificate to dense symmetric
reference, fixed rank/width sweep. Synthetic geometry, CPU certificate
only; no native physics/readout claim. Same exact candidate and base.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .reliable_chart_delta import principal_delta
from .quantized_chart_delta import quantized_candidate
from .quantized_chart_archive import operator_error
def run(d,k,seed):
    rng=np.random.default_rng(seed);U,_=np.linalg.qr(rng.normal(size=(d,14)));V,_=np.linalg.qr(rng.normal(size=(d,14)))
    x=principal_delta(U,V).select(list(range(k)));q,proof=quantized_candidate(x,U,bits=8,epsilon=.2)
    assert proof['admitted']
    ld=[];dd=[];diff=[];low=den=None
    for _ in range(3):
        start=time.perf_counter();low=operator_error(x,q,U);ld.append(time.perf_counter()-start)
        start=time.perf_counter();p=x.project(np.eye(d),U);a=q.project(np.eye(d),U);z=p-a;den=float(np.max(abs(np.linalg.eigvalsh((z+z.T)*.5))));dd.append(time.perf_counter()-start)
        diff.append(abs(low-den));assert abs(low-den)<1e-10
    return dict(width=d,changed_planes=k,lowrank_error=low,dense_error=den,max_difference=max(diff),lowrank_ms=float(np.median(ld))*1000,dense_ms=float(np.median(dd))*1000,speedup=float(np.median(dd)/np.median(ld)),dense_square_coords=d*d,lowrank_factor_coords=d*4*k+(4*k)**2)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    for d in (47,128,512,1024):
        for k in (4,8,14):
            r=run(d,k,234031+d+k);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same synthetic chart candidates; low-rank spectral certificate vs dense symmetric FP64 reference; CPU timings and logical coordinates only',rows=rows,complete=True),indent=2,sort_keys=True)+'\n')
