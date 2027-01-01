"""Native branch-visible vs branch-null readout, using current received contact
vector and same original native event. No extra inference tick or new memory.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest,observe_actual
from observe_pre import observe_pre
from mesh_replay import MeshTyped
from nullspace_readout import NullReadout
from expanded_scan import check_pair
from contact_scan import pair_stats
PHASES=(1,7,22,34,89,144,200)
COMP=('branch','parallel','null','full');ARMS=('typed',)+tuple(a for m in COMP for a in (m,m+'_sham'))

def fork(q,src,k,mode,seed,anchor,w,analytic):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if mode=='typed' else NullReadout(q,**kw,component=mode.removesuffix('_sham'),sham=mode.endswith('_sham'),analytic=analytic)
 with q.evaluation_context(strict_content=True):
    if analytic:
        with observe_pre(q) as (diag,prior):
            if mode!='typed':a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    else:
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def run(seed,root,columns,neurons,device,stochastic,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=stochastic);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[];analytic=not stochastic
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);pairs=[];checks=[];energies=[]
        for i,j in PAIRS:
            a={m:fork(q,src,HELD[i],m,seed,anchor,w,analytic) for m in ARMS};b={m:fork(q,src,HELD[j],m,seed,anchor,w,analytic) for m in ARMS};ticks+=2*len(ARMS)
            row={m:pair_stats(a[m],b[m])[0] for m in ARMS};pairs.append(dict(pair=[i,j],arms=row))
            for k,case in [(i,a),(j,b)]:
              check={m:check_pair(case,m,m+'_sham') for m in COMP};checks.append(dict(key=k,checks=check))
              for v in case['null']['rows'][0]['branches']:energies.append({name:v[name] for name in ('zone','null_energy','parallel_energy','native_dot_residual')})
        print('null',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 for x in pairs)) for m in ARMS],flush=True);out.append(dict(phase=ph,pairs=pairs,checks=checks,energies=energies))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,stochastic=stochastic,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--stochastic',type=int,default=0);p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,bool(a.stochastic),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
