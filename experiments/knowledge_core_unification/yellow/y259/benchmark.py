import json
from pathlib import Path
from statistics import median
from time import perf_counter
from experiments.knowledge_core_unification.hkb.contract import LABELS,encode
from ..y254.test_cohort import AXES
from ..y258.test_refresh import fixture,revise
from .compact import Compact

def timed(f):
    t=perf_counter();x=f();return x,(perf_counter()-t)*1e3
def run():
    rows=[]
    for seed in (21421,21423,21427):
        for width in (256,512):
            for n in (32,96,192):
                b,m,c,panels,samples=fixture(seed,width,n)
                compact={k:Compact.compile(m,*v,*map(LABELS.__getitem__,AXES)) for k,v in panels.items()}
                key=panels['A'][0][0];x,y=samples['A'][0]
                for rev in (1,2):
                    revise(b,key,(int(x),int((y+rev)%3)),rev);new=m.refresh();nc={};nd={}
                    for side in ('A','B'):
                        ta=[];tb=[]
                        for i in range(3):
                            if i%2:
                                (a,sa),t=timed(lambda:c[side].refresh(new));(d,sd),u=timed(lambda:compact[side].refresh(new))
                            else:
                                (d,sd),u=timed(lambda:compact[side].refresh(new));(a,sa),t=timed(lambda:c[side].refresh(new))
                            assert sa==sd and a.plan.joint==d.plan.joint and a.plan.counts==d.plan.counts and a.plan.val_mean_gain==d.plan.val_mean_gain
                            assert a.plan.current() and d.plan.current()
                            ta.append(t);tb.append(u)
                        # Extra serialized proof bytes, excluding shared learned plan and source inventory in it.
                        ab=len(encode([a.fit,a.cal,a.snapshot,a._seal]));db=len(encode([d.manifest,d._seal]))
                        rows.append(dict(seed=seed,width=width,n=n,revision=rev,side=side,mode=sa,
                                         full_manifest_bytes=ab,compact_manifest_bytes=db,
                                         full_ms=median(ta),compact_ms=median(tb),exact=True))
                        nc[side]=a;nd[side]=d
                    c=nc;compact=nd;m=new
                print(seed,width,n,flush=True)
    return dict(scope='same actual owner source-local proof, SHA256 compact commitment; paired timing concurrent native run',rows=rows)
if __name__=='__main__':
    import sys
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,sort_keys=True)+'\n')
