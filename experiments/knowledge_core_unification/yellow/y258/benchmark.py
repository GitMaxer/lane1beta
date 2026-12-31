"""Actual source corrections; selective cohort reuse vs strong fresh compile."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode
from ..y254.cohort import Coupling
from ..y254.test_cohort import AXES
from .test_refresh import fixture,revise

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    rows=[]
    for seed in (21391,21397,21401):
        for width in (256,512):
            for n in (32,96,192):
                b,m,c,panels,samples=fixture(seed,width,n)
                key=panels['A'][0][0];x,y=samples['A'][0]
                for rev in (1,2,3):
                    revise(b,key,(int(x),int((y+rev)%3)),rev);new,mt=timed(m.refresh)
                    nextc={}
                    for side in ('A','B'):
                        old=c[side];fresh_ms=[];reuse_ms=[];mode=None;cache=None
                        for z in range(3):
                            if z%2:
                                f,ft=timed(lambda:Coupling.compile(new,*panels[side],*map(LABELS.__getitem__,AXES)))
                                (cache,mode),rt=timed(lambda:old.refresh(new))
                            else:
                                (cache,mode),rt=timed(lambda:old.refresh(new))
                                f,ft=timed(lambda:Coupling.compile(new,*panels[side],*map(LABELS.__getitem__,AXES)))
                            assert cache is not None and f is not None and cache.plan.current() and not old.plan.current()
                            assert cache.plan.counts==f.counts and cache.plan.joint==f.joint and cache.plan.independent==f.independent
                            assert cache.plan.val_mean_gain==f.val_mean_gain and cache.plan.sign_p==f.sign_p and cache.plan.qualified==f.qualified
                            fresh_ms.append(ft);reuse_ms.append(rt)
                        nextc[side]=cache
                        rows.append(dict(seed=seed,width=width,n=n,revision=rev,side=side,mode=mode,source_entities=n+48,
                                         fresh_ms=median(fresh_ms),reuse_ms=median(reuse_ms),memory_refresh_ms=mt,
                                         snapshot_bytes=len(encode(cache.snapshot)),exact=True))
                    c=nextc;m=new
                print(seed,width,n,'PASS',flush=True)
    return dict(scope='actual HKB same-owner revisions, protected cohort selective proof; paired timing concurrent native seed, no runtime claim',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
