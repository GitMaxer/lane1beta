"""Post-result TRAIN-only objective diagnostic; no heldout scores or model changes."""
import json,time,resource
from pathlib import Path
import numpy as np
from experiment_a4 import *
def audit(s,seed,mode,imbalance,phase):
    rows=make_world(s,seed,mode,imbalance,phase);x,y,_=rows["old_train"];a,b,_=rows["new_train"]
    old=build_stats((x,y));full=add_stats(old,build_stats((a,b)))
    g=reggram(full);c=full[1];w=np.linalg.solve(g,c)
    bank,_=initial(old,min(s.p//3,192));grown,_=grow(bank,full,min(s.p//4,128))
    ref,_=initial(full,len(grown.ids),forced=len(grown.ids))
    energies=(w*(g@w)).sum(0)
    groups={"leaf":slice(0,s.leaves),"parent":slice(s.leaves,s.leaves+s.parents),"grand":slice(-s.grand,None)}
    out={}
    for name,q in (("reuse",grown),("refactor",ref)):
        approx=q.axes@projected(q,g,c);delta=w-approx;loss=(delta*(g@delta)).sum(0)
        out[name]={}
        for n,i in groups.items():
            ratio=1-loss[i]/np.maximum(energies[i],EPS)
            out[name][n]={"fraction_dense_objective_energy":float(energies[i].sum()/energies.sum()),
                        "captured_fraction":float(1-loss[i].sum()/max(EPS,energies[i].sum())),
                        "per_label_median":float(np.median(ratio)),
                        "per_label_under_half":int((ratio<.5).sum())}
    return {"seed":seed,"mode":mode,"imbalance":imbalance,"phase":phase,"energy":out}
if __name__=="__main__":
    start=time.perf_counter();r=[]
    for phase in PHASES:
        for imbalance in IMBALANCES:
            for mode in MODES:
                for seed in SEEDS:
                    r.append(audit(TIERS["large"],seed,mode,imbalance,phase));guard()
                    print(phase,imbalance,mode,seed,"done",flush=True)
    Path("train_energy_audit.json").write_text(json.dumps({"rows":r,"wall_s":time.perf_counter()-start,
        "peakRSS_KiB":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))
