"""Count-neutral search: native physical verification, equal dose, actual
same-state role contrast, genuine MESH output. No label/semantic claim.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest
from observe_pre import observe_pre
from mesh_replay import MeshTyped
from contact_readout import ContactReadout
from feasible_search import FeasibleAdapter
from expanded_scan import check_pair
from contact_scan import pair_stats
from angle_ladder import LadderAdapter
from mesh_replay import MeshReceipt
PHASES=(1,3,7,13,22,34,89,144,200)
ARMS=('typed','analytic','analytic_sham','ladder','ladder_sham','feasible_physio','physio','feasible_headroom','headroom')
class MeshLadder(MeshReceipt,LadderAdapter):pass

def fork(q,src,k,mode,seed,anchor,w):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 if mode=='typed':a=MeshTyped(q,**kw)
 elif mode.startswith('analytic'):a=ContactReadout(q,**kw,mix=.5,sham=mode.endswith('sham'),analytic=True)
 elif mode.startswith('ladder'):a=MeshLadder(q,**kw,method='ladder_joint',sham=mode.endswith('sham'))
 else:a=FeasibleAdapter(q,**kw,mix=.5,control='headroom' if mode.endswith('headroom') else 'physio',sham=not mode.startswith('feasible'))
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
        if mode!='typed':a.prior=prior
        rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 if a.mesh['tick']!=rows[0]['tick']:raise RuntimeError('stale mesh')
 if isinstance(a,FeasibleAdapter):
    for key,(e,m) in a.predictions.items():
        r=diag[key];err=float(np.max(abs(r['margin']-m.reshape(r['margin'].shape))));
        if err>3e-5 or not np.array_equal(e.reshape(r['emitted'].shape),r['emitted']!=0):raise RuntimeError('exact predicted event mismatch')
        row=next(x for x in rows[0]['branches'] if x['zone']==key[1]);row['predict_margin_error']=err
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);pairs=[];checks=[];local=[]
        for i,j in PAIRS:
            a={m:fork(q,src,HELD[i],m,seed,anchor,w) for m in ARMS};b={m:fork(q,src,HELD[j],m,seed,anchor,w) for m in ARMS};ticks+=2*len(ARMS)
            row={m:pair_stats(a[m],b[m])[0] for m in ARMS};pairs.append(dict(pair=[i,j],arms=row))
            for k,case in [(i,a),(j,b)]:
              check={m:check_pair(case,m,n) for m,n in [('analytic','analytic_sham'),('ladder','ladder_sham'),('feasible_physio','physio'),('feasible_headroom','headroom')]};checks.append(dict(key=k,checks=check))
              for name in ('feasible_physio','physio','feasible_headroom','headroom'):
                 for v in case[name]['rows'][0]['branches']:local.append(dict(key=k,zone=v['zone'],arm=name,search=v['search'],math_ns=v['math_ns'],proposal_count_each=v['proposal_count_each'],predict_margin_error=v['predict_margin_error']))
        print('search',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 for x in pairs),sum(x['arms'][m]['bits']>0 and x['arms'][m]['eq_count'] for x in pairs)) for m in ARMS],flush=True);out.append(dict(phase=ph,pairs=pairs,checks=checks,local=local))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
