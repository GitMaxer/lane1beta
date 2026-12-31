"""M100 local refit against full source rebuild, with exact digest parity."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_context_owner import transition_source
from .benchmark_goal_chart_correction import repeats
from .goal_chart_correction import correct

def run(seed,width,ev,users,repeat,n):
    _,_,info=patterns(seed,width,'strict',ev,users,n);o=info['owner'];r=info['registry'];rows=info['evidence']
    src={v['source']:k for k,v in ev.items()};results=[]
    # Sequential updates: each chart's old source was in initial FIT set;
    # every next correction sees all earlier replacements/tombstones.
    for i,chart in enumerate(o.charts):
        old=next((x for x in rows if x.group in chart.groups and x.role=='transition_fit' and x.group in src and src[x.group] in repeat),None)
        if old is None:continue
        row=repeat[src[old.group]];new=transition_source(row['source'],old.participant,old.role,old.state,old.goal,row['before'],row['after'])
        kw=dict(expected_owner=o.digest(),expected_registry=r.digest(),expected_old_source=old.digest())
        runs={};tim={}
        for fast in ((False,True) if i%2 else (True,False)):
            elapsed=[]
            for _ in range(3):
                t=time.perf_counter();runs[fast]=correct(o,r,rows,old.group,new,**kw,local_only=fast);elapsed.append(time.perf_counter()-t)
            tim[fast]=float(np.median(elapsed))
        a,b=runs[False],runs[True]
        assert a==b and a[0].digest()==b[0].digest() and a[1].digest()==b[1].digest() and a[3].digest()==b[3].digest()
        o,r,rows,_=b
        results.append(dict(chart=[old.state,old.goal],full_s=tim[False],local_s=tim[True],speedup=tim[False]/tim[True],exact=True,retired=len(o.retired)))
    return dict(seed=seed,width=width,changes=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);rr=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(86111,512),(98101,256)):
        r=run(seed,width,ev,users,rr,Native(a.assets,seed));out.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact chart-local sequential correction vs full rebuild, includes source digest and old chart verify',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
