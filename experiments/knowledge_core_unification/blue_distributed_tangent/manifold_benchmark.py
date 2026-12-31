"""Fresh adaptive geometry qualification and amortization against same-information
orthogonal full coordinates and packed flat PCA. All inputs actual HKB evidence,
synthetic latent worlds; no native/GPU claims.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from ..hkb.relations import _facts
from .memory import free
from .manifold import fit,ManifoldMemory,_field_from_row
from .manifold_world import calibration,held,write,draw
from .orthogonal import OrthoMemory

SEEDS=(9827,9833,9839)
def timed(f,n=3):
    v=[];r=None
    for _ in range(n):
        t=time.perf_counter_ns();r=f();v.append((time.perf_counter_ns()-t)/1e6)
    return r,{"median_ms":float(np.median(v)),"p95_ms":float(np.quantile(v,.95))}
def control(seed,body):
    rows,_=_facts(body,HOME,("sense",));x=np.stack([free(_field_from_row(r)) for r,g in rows if r.partition=="fit"])
    rng=np.random.default_rng(seed+20000);sh=x.copy()
    for i in range(0,x.shape[1],3):sh[:,i:i+3]=x[rng.permutation(len(x)),i:i+3]
    rank=lambda a:int(np.linalg.matrix_rank(a-a.mean(0),tol=1e-10))
    return dict(joint_rank=rank(x),shuffled_joint_rank=rank(sh),local_rank_sum=sum(rank(x[:,i:i+3]) for i in range(0,x.shape[1],3)))
def panel(seed,width,n,tail,chart,b,states,q):
    ks=tuple(address(Query.parse(x)) for x in q.values())
    m,mt=timed(lambda:ManifoldMemory.acquire(b,("sense",),(chart,),width=width,seed=seed))
    o,ot=timed(lambda:OrthoMemory.acquire(b,("sense",),width=width,seed=seed))
    ma,mb=timed(lambda:m.read_batch(ks));oa,ob=timed(lambda:o.read_batch(ks))
    errors=[float(np.max(np.abs(values(ma[k][1])-values(oa[k][1])))) for k in ks]
    a=m.allocation();r=o.allocation()
    total=a["payload"]+a["directory"]+a["chart_bytes"]+a["generation_and_epoch"]
    ref=r["payload"]+r["directory"]+r["generation_and_epoch"]
    # Strong exact packed flat reference, same codebook and directory proxy.
    packed=a["coefficients"]*8+a["directory"]+a["chart_bytes"]+a["generation_and_epoch"]
    return dict(seed=seed,width=width,n=n,ood_fraction=tail,correct=sum(e<1e-10 for e in errors),max_error=max(errors),
                manifold=a,orthogonal=r,manifold_total=total,orthogonal_total=ref,flat_pca_total_proxy=packed,
                manifold_build=mt,orthogonal_build=ot,manifold_batch=mb,orthogonal_batch=ob)
def main(path):
    out=dict(controls=[],panels=[])
    dest=Path(path)
    for seed in SEEDS:
        b=calibration(seed);c=fit(b,HOME,"sense");ind=fit(calibration(seed,"independent"),HOME,"sense")
        spurious=fit(calibration(seed,"spurious"),HOME,"sense")
        out["controls"].append(dict(seed=seed,rank=c.rank,accepted=c.accepted,fit_error=c.fit_error,cal_error=c.cal_error,
                                    independent_rank=ind.rank,independent_accepted=ind.accepted,
                                    spurious_rank=spurious.rank,spurious_accepted=spurious.accepted,spurious_cal_error=spurious.cal_error,
                                    **control(seed,b)))
        for n in (32,128,256):
            for tail in (0.,.25,.5,1.):
                b,states,q=held(seed,n,tail)
                for width in (256,512):
                    r=panel(seed,width,n,tail,c,b,states,q);out["panels"].append(r)
                    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                    print(seed,width,n,tail,r["correct"],r["manifold"]["compressed"],r["manifold_total"],r["orthogonal_total"],flush=True)
if __name__=="__main__":main(sys.argv[1])
