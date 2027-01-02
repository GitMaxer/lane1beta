"""Full-topology bounded actual source contrast without redundant angle arms.
One predeclared natural phase, typed/aligned .60/matched sham, four held
pairs, native per-tick device proof. Device equality evaluated on same seed.
"""
from __future__ import annotations
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD,PAIRS
from phase_scan import _actual_tick,_checkpoint,_native_sha,phase_digest,cmp,metrics
from expanded_scan import fork,check_pair
ARMS=('typed','aligned60','sham60')
def run(seed,root,columns,neurons,device,stochastic,phase):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;begin=time.perf_counter()
 def dev():
    ds={str(c.pyr.v_s.device) for c in q.moe_cortex.columns}|{str(c.w_ff.w_slow.device) for c in q.moe_cortex.columns}
    if any(not x.startswith(device) for x in ds):raise RuntimeError('device drift')
 try:
    with q.evaluation_context(strict_content=True):
      while history<phase:
        dev();_actual_tick(q,src,FIT[history%len(FIT)],'stock');dev();history+=1;ticks+=1
      anchor=phase_digest(q);cases=[];checks=[]
      for k in HELD:
        a={}
        for m in ARMS:
            dev();a[m]=fork(q,src,k,m,seed,anchor,w);dev();ticks+=1
        checks.append(dict(key=k,comparison=check_pair(a,'aligned60','sham60'),arms={m:metrics(v) for m,v in a.items()}));cases.append(a)
      pairs=[]
      for i,j in PAIRS:
        p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS};
        if any(not r['same_sensory'] or not r['same_route'] or r['counts']['positive_matched']!=r['counts']['common_slots'] for r in p.values()):raise RuntimeError('matched role pair')
        pairs.append(dict(pair=[i,j],arms=p))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=device,verified_ticks=ticks,stochastic=stochastic,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w,torch_version=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=='cuda' else None,wall_seconds=time.perf_counter()-begin,phases=[dict(prefix_ticks=phase,role_pairs=pairs,cases=checks)])
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=8);p.add_argument('--neurons',type=int,default=512);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--stochastic',type=int,default=0);p.add_argument('--phase',type=int,default=34);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,bool(a.stochastic),a.phase);a.output.write_text(json.dumps(r,allow_nan=False,indent=2));print(json.dumps({k:r[k] for k in ('seed','actual_ticks','device','wall_seconds')}),flush=True)
