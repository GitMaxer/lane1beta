"""Fresh noisy calibration. Compare generic RPCA+masked ALS, competing vs
coexisting rules, independent null and two-outlier stress. Held M exact.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.contract import Query
from ..hkb.superposition import address,values
from .robust_world import calibration
from .robust_calibration import fit_robust
from .consensus_geometry import fit_consensus
from .residual_world import held
from .manifold import ManifoldMemory
from .orthogonal import OrthoMemory

SEEDS=(10217,10223,10229,10231)
def summary(r):
    return dict(rank=r.rank,fit_exact=r.fit_exact,cal_exact=r.cal_exact,fit_total=r.fit_total,cal_total=r.cal_total,
                admitted=r.chart is not None,rules=list(r.rules))
def run(seed):
    b=calibration(seed)
    t=time.perf_counter_ns();p=fit_robust(b,HOME,"sense");rpca_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns();c=fit_consensus(b,HOME,"sense");consensus_ms=(time.perf_counter_ns()-t)/1e6
    compete=fit_consensus(b,HOME,"sense",pair_mode="compete")
    null=fit_consensus(calibration(seed,structured=False),HOME,"sense")
    two=fit_consensus(calibration(seed,noise=2),HOME,"sense",max_outliers=2)
    panels=[]
    if c.chart is not None:
        for noise in (1,2):
            b,s,q=held(seed,128,noise);keys=tuple(address(Query.parse(x)) for x in q.values())
            for width in (256,512):
                m=ManifoldMemory.acquire(b,("sense",),(c.chart,),width=width,seed=seed,residual_limit=2)
                o=OrthoMemory.acquire(b,("sense",),width=width,seed=seed)
                a=m.read_batch(keys);r=o.read_batch(keys)
                es=[float(np.max(abs(values(a[k][1])-values(r[k][1])))) for k in keys]
                panels.append(dict(width=width,noise=noise,exact=sum(e<1e-10 for e in es),n=len(keys),max_error=max(es),
                                   compressed=m.allocation()["compressed"],residual_slots=m.allocation()["residual_slots"]))
    return dict(seed=seed,rpca_admitted=p.chart is not None,rpca_rank=p.chosen_rank,rpca_trials=list(p.trials),
                rpca_ms=rpca_ms,consensus=summary(c),consensus_ms=consensus_ms,compete=summary(compete),
                independent_null=summary(null),two_outlier=summary(two),held=panels)
def main(path):
    out=[]
    for seed in SEEDS:
        r=run(seed);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        print(seed,r["consensus"]["rank"],r["consensus"]["admitted"],r["compete"]["rank"],r["compete"]["admitted"],
              r["rpca_admitted"],r["independent_null"]["admitted"],r["two_outlier"]["admitted"],flush=True)
if __name__=="__main__":main(sys.argv[1])
