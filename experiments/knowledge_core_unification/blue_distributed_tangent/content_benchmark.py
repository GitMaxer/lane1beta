"""Actual compressed M identity-free search, exact metric / strong decoded scan.
Fresh source data, same-query changed-memory tests in test_content.py.
"""
import json,time,sys
from pathlib import Path
import numpy as np
from ..hkb.bound_world import HOME
from ..hkb.lattice import Field
from .manifold import fit,ManifoldMemory
from .manifold_world import calibration,held,write
from .content import search

SEEDS=(9863,9869,9871)
def cue(state,drop=0):return Field(tuple(sorted((i,level,p) for i,(level,p) in state.items())[drop:]))
def panel(seed,width,n,tail,partial):
    chart=fit(calibration(seed),HOME,"sense");b,states,_=held(seed,n,tail)
    if partial:
        for j,who in enumerate(sorted(states)):
            if j%4:write(b,who,dict(list(states[who].items())[:4]),1)
    m=ManifoldMemory.acquire(b,("sense",),(chart,),width=width,seed=seed)
    rng=np.random.default_rng(seed+width+n)
    keys=sorted(states)
    if partial:keys=keys[::4]
    selection=rng.choice(keys,min(24,len(keys)),replace=False)
    records=[]
    for who in selection:
        for drop in (0,3):
            q=cue(states[who],drop)
            args=(m,HOME,"sense","agent","patient",q)
            t=time.perf_counter_ns();a=search(*args,prune=False,reference=True);rms=(time.perf_counter_ns()-t)/1e6
            t=time.perf_counter_ns();r=search(*args,prune=False);dms=(time.perf_counter_ns()-t)/1e6
            t=time.perf_counter_ns();p=search(*args,prune=True);pms=(time.perf_counter_ns()-t)/1e6
            ad={x.address:x.distance for x in a.hits};rd={x.address:x.distance for x in r.hits};pd={x.address:x.distance for x in p.hits}
            common=set(ad)&set(rd)&set(pd)
            err=max([max(abs(ad[k]-rd[k]),abs(ad[k]-pd[k])) for k in common] or [0.])
            same=(a.status,a.candidate,a.eligible,a.tied)==(r.status,r.candidate,r.eligible,r.tied)==(p.status,p.candidate,p.eligible,p.tied)
            records.append(dict(who=str(who),drop=drop,same_decision=same,
                                same_topk=set(ad)==set(rd)==set(pd),max_common_error=err,
                                status=a.status,correct_candidate=a.candidate is not None and a.candidate[5]==who,
                                decoded_pages=a.decoded_pages,pruned_pages=p.decoded_pages,
                                reference_ms=rms,direct_ms=dms,pruned_ms=pms))
    return dict(seed=seed,width=width,n=n,ood_fraction=tail,partial=partial,rows=records)
def main(path):
    out=[]
    for seed in SEEDS:
        for width in (256,512):
            for n in (128,256):
                for partial in (False,True):
                    r=panel(seed,width,n,.25,partial);out.append(r);Path(path).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
                    print(seed,width,n,partial,sum(x["same_decision"] for x in r["rows"]),len(r["rows"]),flush=True)
if __name__=="__main__":main(sys.argv[1])
