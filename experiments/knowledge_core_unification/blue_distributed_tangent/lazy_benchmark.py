"""Fresh masked/noisy source data and parent-only restriction descriptors.
Measure persistent payload+directory+parent charts and explicit derived basis
array cache, vs eager repeated charts and exact full coordinates.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .partial_world import calibration,held
from .partial_consensus import fit_partial
from .lazy_restriction import LazyRestrictionMemory
from .manifold import ManifoldMemory
from .restricted import discover_restrictions
from .orthogonal import OrthoMemory

SEEDS=(10289,10293,10301)
def cost(a):return sum(a.get(k,0) for k in ("payload","directory","chart_bytes","generation_and_epoch"))
def main(path):
    out=[]
    for seed in SEEDS:
        for missing,noise in ((1,1),(2,0)):
            r=fit_partial(calibration(seed,missing=missing,noise=noise),HOME,"sense",max_outliers=noise)
            if r.chart is None:
                out.append(dict(seed=seed,missing=missing,noise=noise,admitted=False));continue
            for n in (128,512,1024):
                b,s,q=held(seed,n,missing,noise)
                restrictions=discover_restrictions(b,("sense",),(r.chart,),max_masks=32)
                for width in (256,512):
                    t=time.perf_counter_ns();m=LazyRestrictionMemory.acquire(b,("sense",),(r.chart,),width=width,residual_limit=noise);build=(time.perf_counter_ns()-t)/1e6
                    eager=ManifoldMemory.acquire(b,("sense",),restrictions,width=width,residual_limit=noise)
                    full=OrthoMemory.acquire(b,("sense",),width=width)
                    ks=tuple(address(Query.parse(x)) for x in q.values())
                    a=m.read_batch(ks);z=full.read_batch(ks)
                    errors=[float(np.max(abs(values(a[k][1])-values(z[k][1])))) for k in ks]
                    A=m.allocation();E=eager.allocation();F=full.allocation()
                    out.append(dict(seed=seed,width=width,missing=missing,noise=noise,n=n,admitted=True,rank=r.rank,
                                    exact=sum(e<1e-10 for e in errors),max_error=max(errors),lazy=A,eager=E,full=F,
                                    lazy_bytes=cost(A),lazy_with_derived_arrays=cost(A)+A["derived_basis_array_bytes"],
                                    eager_bytes=cost(E),full_bytes=cost(F),build_ms=build))
                    Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                    print(seed,width,missing,noise,n,A["compressed"],cost(A),cost(E),cost(F),flush=True)
if __name__=="__main__":main(sys.argv[1])
