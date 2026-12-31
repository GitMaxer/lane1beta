"""Fresh missing-facet calibration, exact observed-subset recovery and cost.
Restricted charts are deterministic projections; no unknown facet is filled.
Many masks can make chart overhead uneconomical, which is measured.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .partial_world import calibration,held
from .partial_consensus import fit_partial
from .restricted import discover_restrictions
from .manifold import ManifoldMemory
from .orthogonal import OrthoMemory
from .adaptive import AdaptiveMemory

SEEDS=(10267,10271,10277)
def main(path):
    out=[]
    for seed in SEEDS:
        for missing,noise in ((1,1),(2,0),(2,1)):
            b=calibration(seed,missing=missing,noise=noise);r=fit_partial(b,HOME,"sense",max_outliers=noise)
            null=fit_partial(calibration(seed,missing=missing,noise=noise,structured=False),HOME,"sense",max_outliers=noise)
            panel=dict(seed=seed,missing=missing,noise=noise,rank=r.rank,fit=r.fit_compressible,fit_total=r.fit_total,
                       cal=r.cal_compressible,cal_total=r.cal_total,admitted=r.chart is not None,null_admitted=null.chart is not None,held=[])
            if r.chart is not None:
                for n in (128,512):
                    b,s,q=held(seed,n,missing,noise);charts=discover_restrictions(b,("sense",),(r.chart,),max_masks=32)
                    reg=OrthoMemory.acquire(b,("sense",));m=ManifoldMemory.acquire(b,("sense",),charts,residual_limit=noise)
                    a=AdaptiveMemory.acquire(b,("sense",),charts,residual_limit=noise)
                    keys=tuple(address(Query.parse(x)) for x in q.values());reference=reg.read_batch(keys);raw=m.read_batch(keys);chosen=a.backend.read_batch(keys)
                    errors=[]
                    for k in keys:
                        assert raw[k][1].mask==chosen[k][1].mask==reference[k][1].mask
                        assert raw[k][1].mask.bit_count()==8-missing
                        errors.append(max(float(np.max(abs(values(x[k][1])-values(reference[k][1])))) for x in (raw,chosen)))
                    panel["held"].append(dict(n=n,exact=sum(e<1e-10 for e in errors),max_error=max(errors),chart_count=len(charts),
                                              compressed=m.allocation()["compressed"],residual=m.allocation()["residual_slots"],
                                              forced=m.allocation(),adaptive=a.allocation(),decision=a.decision.__dict__))
            out.append(panel);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
            print(seed,missing,noise,r.rank,r.chart is not None,null.chart is not None,[(x["n"],x["compressed"],x["decision"]["reason"]) for x in panel["held"]],flush=True)
if __name__=="__main__":main(sys.argv[1])
