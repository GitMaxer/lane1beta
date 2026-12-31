"""Large real HKB software-state search with partial observed masks;
compare full orthogonal exact search, parent-only chart and indexed lazy.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.lattice import Field
from .partial_consensus import fit_partial
from .partial_world import calibration,held
from .lazy_restriction import LazyRestrictionMemory
from .orthogonal import OrthoMemory
from .content import search
from .index_plan import IndexPlan

def panel(seed,width,missing,noise):
    model=fit_partial(calibration(seed,missing=missing,noise=noise),HOME,"sense",max_outliers=noise)
    if model.chart is None:return dict(seed=seed,width=width,missing=missing,noise=noise,admitted=False)
    b,s,_=held(seed,1024,missing,noise)
    m=LazyRestrictionMemory.acquire(b,("sense",),(model.chart,),width=width,seed=seed,residual_limit=noise)
    o=OrthoMemory.acquire(b,("sense",),width=width,seed=seed)
    t=time.perf_counter_ns();plan=IndexPlan.compile(m,max_bytes=1<<20);compile_ms=(time.perf_counter_ns()-t)/1e6
    rng=np.random.default_rng(seed+width);rows=[]
    for who in rng.choice(list(s),12,replace=False):
        q=Field(tuple(sorted((i,level,p) for i,(level,p) in s[who].items())))
        args=(HOME,"sense","agent","patient",q);times={};results={}
        order=("full","lazy","indexed") if len(rows)%2==0 else ("indexed","lazy","full")
        for mode in order:
            t=time.perf_counter_ns()
            if mode=="full":r=search(o,*args,prune=False,max_pages=256)
            else:r=search(m,*args,prune=False,max_pages=256,index_plan=plan if mode=="indexed" else None)
            results[mode]=r;times[mode]=(time.perf_counter_ns()-t)/1e6
        ref=results["full"];rr={h.address:h.distance for h in ref.hits};parity=True;err=0.
        for mode in ("lazy","indexed"):
            r=results[mode];d={h.address:h.distance for h in r.hits}
            parity &= (ref.status,ref.candidate,ref.tied,set(rr))==(r.status,r.candidate,r.tied,set(d))
            err=max(err,max([abs(rr[k]-d[k]) for k in set(rr)&set(d)] or [0.]))
        rows.append(dict(parity=bool(parity),error=err,times=times))
    return dict(seed=seed,width=width,missing=missing,noise=noise,admitted=True,rows=rows,
                full=o.allocation(),lazy=m.allocation(),index_bytes=plan.nbytes(),compile_ms=compile_ms)
def main(path):
    out=[]
    for seed in (10371,10373):
        for width in (256,512):
            for missing,noise in ((1,1),(2,0)):
                d=panel(seed,width,missing,noise);out.append(d);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                print(seed,width,missing,d["admitted"],sum(r["parity"] for r in d.get("rows",[])),flush=True)
if __name__=="__main__":main(sys.argv[1])
