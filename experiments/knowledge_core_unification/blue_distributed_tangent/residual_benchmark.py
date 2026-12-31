"""Fresh sparse perturbations of source-backed fields; no denoising truth.
Exact residual coding + cost admission vs full and exact-only chart.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration
from .residual_world import held
from .adaptive import AdaptiveMemory
from .orthogonal import OrthoMemory

SEEDS=(10079,10091,10099)
def size(a):return sum(a.get(k,0) for k in ("payload","directory","chart_bytes","generation_and_epoch"))
def panel(seed,width,n,noise):
    chart=fit(calibration(seed),HOME,"sense");b,s,q=held(seed,n,noise)
    keys=tuple(address(Query.parse(x)) for x in q.values())
    t=time.perf_counter_ns();a=AdaptiveMemory.acquire(b,("sense",),(chart,),width=width,residual_limit=2)
    build=(time.perf_counter_ns()-t)/1e6
    m=ManifoldMemory.acquire(b,("sense",),(chart,),width=width,residual_limit=2)
    p=ManifoldMemory.acquire(b,("sense",),(chart,),width=width)
    o=OrthoMemory.acquire(b,("sense",),width=width)
    ref=o.read_batch(keys);raw=m.read_batch(keys);selected=a.backend.read_batch(keys)
    err=max(max(float(np.max(abs(values(x[k][1])-values(ref[k][1])))) for k in keys) for x in (raw,selected))
    return dict(seed=seed,width=width,n=n,noise_facets=noise,exact=n if err<1e-10 else 0,max_error=err,
                full=o.allocation(),exact_only=p.allocation(),residual=m.allocation(),decision=a.decision.__dict__,
                adaptive=a.allocation(),full_bytes=size(o.allocation()),residual_bytes=size(m.allocation()),
                exact_only_bytes=size(p.allocation()),adaptive_build_ms=build)
def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            for n in (128,256):
                for noise in (1,2,3,8):
                    r=panel(seed,width,n,noise);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                    print(seed,width,n,noise,r["exact"],r["residual"]["residual_slots"],r["decision"]["reason"],flush=True)
if __name__=="__main__":main(sys.argv[1])
