"""Fresh unlabeled local chart discovery. All basis/rank/cost chosen FIT;
CAL admission, held OOD full fallback. No mode or target ID exposed.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query,encode
from ..hkb.superposition import address,values
from .manifold import fit,ManifoldMemory
from .manifold_union import fit_union
from .union_world import calibration,held
from .orthogonal import OrthoMemory

SEEDS=(9953,9959,9967,9973,9979)
def total(a):return sum(a[k] for k in ("payload","directory","chart_bytes","generation_and_epoch"))
def bundled_chart_bytes(charts):
    # Explicit byte-count experiment: shared group table plus exact chart
    # arrays and metadata/digest. No restoration/serving ABI claimed.
    groups=[];records=[];arrays=bytearray()
    for c in charts:
        if c.groups not in groups:groups.append(c.groups)
        metadata=c.metadata();metadata[7]=groups.index(c.groups)
        records.append([metadata,len(c.mean),len(c.axes),c.digest,c.epoch])
        arrays.extend(c.mean);arrays.extend(c.axes)
    header=encode(["hkb.chart-bundle.measurement.v1",groups,records])
    return len(header)+len(arrays)+8

def panel(seed,width,n,tail,global_chart,union,b,q):
    ks=tuple(address(Query.parse(x)) for x in q.values())
    a=ManifoldMemory.acquire(b,("sense",),(global_chart,),width=width,seed=seed)
    u=ManifoldMemory.acquire(b,("sense",),union.charts,width=width,seed=seed)
    o=OrthoMemory.acquire(b,("sense",),width=width,seed=seed)
    ref=o.read_batch(ks);aa=a.read_batch(ks);uu=u.read_batch(ks)
    err=max(max(float(np.max(np.abs(values(x[k][1])-values(ref[k][1])))) for k in ks) for x in (aa,uu))
    A,U,O=a.allocation(),u.allocation(),o.allocation()
    bundle=bundled_chart_bytes(union.charts)
    return dict(seed=seed,width=width,n=n,ood_fraction=tail,max_error=err,exact=n if err<1e-10 else 0,
                global_allocation=A,union_allocation=U,orthogonal_allocation=O,global_total=total(A),
                union_total=total(U),union_bundle_total=total(U)-U["chart_bytes"]+bundle,
                bundle_bytes=bundle,orthogonal_total=sum(O[k] for k in ("payload","directory","generation_and_epoch")))

def main(path):
    out=dict(qualification=[],panels=[])
    dest=Path(path)
    for seed in SEEDS:
        b=calibration(seed);t=time.perf_counter_ns();g=fit(b,HOME,"sense");u=fit_union(b,HOME,"sense",seed=seed+10)
        ms=(time.perf_counter_ns()-t)/1e6
        negative=fit_union(calibration(seed, false=True),HOME,"sense",seed=seed+10)
        out["qualification"].append(dict(seed=seed,global_rank=g.rank,global_accepted=g.accepted,
                                         local=list(u.receipts),fit_cost=u.fit_cost,baseline_cost=u.baseline_cost,
                                         candidate_count=u.candidates,trials=u.trials,compile_ms=ms,
                                         spurious_accepted=len(negative.charts)))
        for n in (128,256,512):
            for tail in (0.,.25):
                b,states,q=held(seed,n,tail)
                for width in (256,512):
                    r=panel(seed,width,n,tail,g,u,b,q);out["panels"].append(r)
                    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                    print(seed,width,n,tail,r["union_allocation"]["compressed"],r["global_total"],r["union_total"],r["union_bundle_total"],flush=True)
if __name__=="__main__":main(sys.argv[1])
