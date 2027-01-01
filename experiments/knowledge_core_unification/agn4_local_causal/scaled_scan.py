"""Native 4×64/8×128 scalability and actual stochastic OU control.
Independent sources, same RNG state rollback, no analytic prediction claim on
stochastic path and no extra ticks per read. Real top-k active experts.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD,PAIRS
from expanded_scan import fork,check_pair
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,cmp,metrics
PHASES=(1,13,34,89,144,200)
ARMS=('stock','typed','aligned35','sham35','aligned60','sham60')
def run(seed,root,columns,neurons,stochastic,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in PHASES[:1] if quick else PHASES:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in HELD:
                a={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(a)
                comparison={str(n):check_pair(a,'aligned'+str(n),'sham'+str(n)) for n in (35,60)}
                cases.append(a);results.append(dict(key=k,arms={m:metrics(v) for m,v in a.items()},comparisons=comparison))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS}
                if any(not v['same_sensory'] or not v['same_route'] for v in p.values()):raise RuntimeError('same cue stochastic role route')
                pairs.append(dict(pair=[i,j],arms=p))
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('scale',seed,columns,neurons,stochastic,phase,[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,stochastic=stochastic,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--stochastic',type=int,choices=(0,1),default=0);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),a.columns,a.neurons,bool(a.stochastic),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
