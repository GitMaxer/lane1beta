import json
from pathlib import Path
from statistics import median
from time import perf_counter
from experiments.knowledge_core_unification.hkb.contract import LABELS
from ..y254.cohort import Coupling
from ..y254.test_cohort import AXES
from ..y258.test_refresh import fixture,revise
from .incremental import Incremental

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    rows=[]
    for seed in (21441,21443,21447):
        for width in (256,512):
            for n in (32,96,192):
                b,m,c,panels,samples=fixture(seed,width,n)
                inc={k:Incremental.compile(m,*v,*map(LABELS.__getitem__,AXES)) for k,v in panels.items()}
                key=panels['A'][0][0];x,y=samples['A'][0]
                for rev in (1,2):
                    revise(b,key,(int(x),int((y+rev)%3)),rev);new=m.refresh();nc={}
                    for side in ('A','B'):
                        ta=[];tb=[]
                        for i in range(3):
                            if i%2:
                                f,t=timed(lambda:Coupling.compile(new,*panels[side],*map(LABELS.__getitem__,AXES)));(d,mode,k),u=timed(lambda:inc[side].refresh(new))
                            else:
                                (d,mode,k),u=timed(lambda:inc[side].refresh(new));f,t=timed(lambda:Coupling.compile(new,*panels[side],*map(LABELS.__getitem__,AXES)))
                            assert d.plan.joint==f.joint and d.plan.counts==f.counts and d.plan.independent==f.independent
                            assert d.plan.val_mean_gain==f.val_mean_gain and d.plan.sign_p==f.sign_p and d.plan.qualified==f.qualified
                            assert d.plan.current() and not inc[side].plan.current()
                            ta.append(t);tb.append(u)
                        rows.append(dict(seed=seed,width=width,n=n,revision=rev,side=side,mode=mode,changed=k,total=len(d.entries),
                                         full_ms=median(ta),incremental_ms=median(tb),exact=True))
                        nc[side]=d
                    inc=nc;m=new
                print(seed,width,n,flush=True)
    return dict(scope='actual HKB same-owner local source revision; exact changed-page cohort requalification; paired timing concurrent native experiment',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
