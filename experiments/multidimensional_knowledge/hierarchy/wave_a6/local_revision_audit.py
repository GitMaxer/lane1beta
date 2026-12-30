"""Postflight source-row replacement arithmetic; no model fitting or heldout."""
import json,time,resource
from pathlib import Path
import numpy as np
from experiment_a6 import *
def replace(st,x,y,z,t):
    oldids=np.flatnonzero(y[:S.leaves]);newids=np.flatnonzero(t[:S.leaves])
    co=st.count.copy();su=st.raw_sum.copy()
    co[oldids]-=1;su[oldids]-=x
    co[newids]+=1;su[newids]+=z
    if np.min(co)<0:raise ValueError("unobserved source retraction")
    return LocalStats(co,su,st.n,st.total-x+z,st.xx-np.outer(x,x)+np.outer(z,z)).freeze(),np.union1d(oldids,newids)
def run():
    start=time.perf_counter();out=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    rows=make_world(seed,mode,imbalance,phase);x,y,_=rows["new_train"]
                    orig=local_stats(x,y);t0=time.perf_counter()
                    z,changed=replace(orig,x[7],y[7],x[13],y[13]);update=time.perf_counter()-t0
                    xx=x.copy();yy=y.copy();xx[7]=x[13];yy[7]=y[13];t0=time.perf_counter()
                    oracle=local_stats(xx,yy,block=383);replay=time.perf_counter()-t0
                    untouched=np.ones(S.leaves,dtype=bool);untouched[changed]=False
                    out.append({"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"touched_rows":len(changed),
                      "counts_exact":bool(np.array_equal(z.count,oracle.count)),
                      "untouched_bytes_exact":bool(np.array_equal(z.raw_sum[untouched],orig.raw_sum[untouched])),
                      "raw_sum_max_error":float(np.max(np.abs(z.raw_sum-oracle.raw_sum))),"total_max_error":float(np.max(np.abs(z.total-oracle.total))),
                      "covariance_moment_max_error":float(np.max(np.abs(z.xx-oracle.xx))),
                      "update_ms":update*1e3,"replay_ms":replay*1e3})
                    guard()
    Path("local_revision_audit.json").write_text(json.dumps({"rows":out,"wall_s":time.perf_counter()-start,
                      "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
if __name__=="__main__":run()
