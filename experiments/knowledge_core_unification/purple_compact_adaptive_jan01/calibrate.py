"""DEV-ONLY geometry timing calibration; no held worlds or query labels."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from itertools import combinations
import json
import numpy as np
from ..hkb.compact_hybrid import decode
from ..hkb.compact_batch import factor_decode
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_complete_issuance_jan01.complete import _same_field
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_walsh_jan01.benchmark import make
from ..purple_compact_walsh_jan01.walsh import Layout,PairCache,build_factor,solve_page
from .decoder import Spec,DenseFactor,CostModel,OPS,decode_dense

DEV=((22001,36,'mixed'),(22003,48,'skew'),(22007,18,'dense'),(22009,24,'mixed'))

def timed(fn,count):
    times=[];result=None
    for _ in range(count):
        t=perf_counter_ns();result=fn();times.append((perf_counter_ns()-t)/1e6)
    return result,median(times)

def fit(rows,op):
    selected=[r for r in rows if r['timings'].get(op)is not None]
    a=np.asarray([r['features'][op]for r in selected],float);b=np.asarray([r['timings'][op]for r in selected],float)
    # Tiny nonnegative weighted least squares via exhaustive feature subsets;
    # normalize output by cost so dense large pages do not swamp small ones.
    w=1./np.maximum(.025,b);best=None
    for size in range(1,a.shape[1]+1):
        for cols in combinations(range(a.shape[1]),size):
            sub=a[:,cols]*w[:,None];x=np.linalg.lstsq(sub,b*w,rcond=None)[0]
            if np.min(x)<-1e-10:continue
            co=np.zeros(a.shape[1]);co[list(cols)]=np.maximum(x,0.)
            err=float(np.mean(((a@co-b)*w)**2))
            if best is None or err<best[0]:best=(err,co)
    if best is None:co=np.array([median(b)]+[0.]*(a.shape[1]-1))
    else:co=best[1]
    predict=np.maximum(.005,a@co);relative=np.abs(predict-b)/np.maximum(.025,b)
    return list(map(float,co)),dict(samples=len(selected),median_relative=float(np.median(relative)),p90_relative=float(np.percentile(relative,90)))

def main():
    rows=[];loc=Path(__file__).parent
    for seed,n,regime in DEV:
        b,_,_,_=make(seed,n,regime);g=CompactGate(b,CodecPolicy(('sense',),seed,'compact','context',n*4096+65536,1<<20,128<<10),2**30)
        for page in g.issued.pages:
            s=Spec.from_page(page);features={op:list(map(float,s.features(op)))for op in OPS}
            exact,em=timed(lambda:decode(page.slots,page.width,page.seed,page.geo,page.mode,page.payload),5)
            assert exact is not None
            expected={z.key:factual(b,_probe(z.key)).paired for z in page.slots}
            assert all(_same_field(exact[k],expected[k])for k in exact)
            dense,db=timed(lambda:DenseFactor.build(page),3)
            if dense:
                found,dw=timed(lambda:decode_dense(page,dense,s.key),9)
                assert found and all(_same_field(found[k],exact[k])and _same_field(found[k],expected[k])for k in found)
            else:db=dw=None
            l=Layout.from_page(page,True)
            f,wb=timed(lambda:build_factor(l,PairCache(0)),3)
            if f:
                found,ww=timed(lambda:solve_page(page,f,'numpy')if f.intact()else None,9)
                assert found and all(_same_field(found[k],exact[k])and _same_field(found[k],expected[k])for k in found)
            else:wb=ww=None
            rows.append(dict(seed=seed,n=n,regime=regime,layout=s.wire(),features=features,timings=dict(exact=em,dense_build=db,dense_warm=dw,walsh_build=wb,walsh_warm=ww),dense_bytes=dense.bytes()if dense else None,walsh_bytes=f.bytes()if f else None))
        print('dev',seed,regime,len(g.issued.pages),flush=True)
    coefficients={};errors={}
    for op in OPS:coefficients[op],errors[op]=fit(rows,op)
    # Leave-one-dev-world out predictive error, before any held benchmark.
    cross={}
    for op in OPS:
        all_errors=[]
        for seed,_,_ in DEV:
            train=[r for r in rows if r['seed']!=seed];test=[r for r in rows if r['seed']==seed and r['timings'].get(op)is not None]
            co,_=fit(train,op)
            for r in test:all_errors.append(abs(max(.005,float(np.dot(co,r['features'][op])))-r['timings'][op])/max(.025,r['timings'][op]))
        cross[op]=dict(median_relative=float(np.median(all_errors)),p90_relative=float(np.percentile(all_errors,90)))
    # Forecast hyperparameters fixed before any held worlds are constructed.
    model=dict(version='hkb.geometry-cost.dev.v2',dev=[list(x)for x in DEV],coefficients=coefficients,horizon=32,interval=16,prior_weight=4.,initial_touches=2.,unit=4096,training_error=errors,leave_world_out_error=cross)
    CostModel.parse(model)
    (loc/'calibration_data.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    (loc/'model.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    print(json.dumps(model,indent=2),flush=True)
if __name__=='__main__':main()
