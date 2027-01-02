"""Actual diagnostic fork plus coordinated event search; exact actual global
count and same source/angle conservation; local one-window search controls.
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
from global_event_search import make_slot,choose,GlobalAdapter
from blue_contact_native.upstream.native_adapter import array
from contact_readout import direction
from search_scan import fork as local_fork
from contact_scan import pair_stats
from expanded_scan import check_pair
PHASES=(1,3,7,22,34,89,144,200)
ARMS=('typed','search_random','random','global','global_random')
def typed_plan(q,src,k,seed,anchor,w):
 a=MeshTyped(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    slots={}
    for b in rows[0]['branches']:
        z=b['zone'];key=(rows[0]['tick'],z);p=prior[key];g=torch.as_tensor(np.asarray(b['tree_conductance']),dtype=torch.float32,device=p.g_ampa.device);delta=np.asarray(b['presented_raw_projection'])-np.asarray(b['base_raw_projection']);alpha=array(q.moe_cortex.columns[z].dendrite.alpha).astype(float);ct=np.asarray(b['delivered'],float);ff=array(q.moe_cortex.columns[z].w_ff.w_slow).astype(float);d=direction(alpha,delta,ff,ct,.5);sp=make_slot(p,g,d,ct.reshape(-1),z,seed+11000+z)
        if not np.array_equal(sp.base_events.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('typed antecedent prediction mismatch')
        slots[z]=sp
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('typed rollback')
 ids=sorted(slots);plan=choose([slots[z] for z in ids]);choices=dict(zip(ids,plan['path']));return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh),slots,choices,plan

def global_fork(q,src,k,seed,anchor,w,slots,choices,sham):
 a=GlobalAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,slots=slots,choices=choices,sham=sham)
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):a.prior=prior;rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('global rollback')
 for key,(e,m) in a.predictions.items():
    if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('global predicted event mismatch')
 if rows[0]['spike_count']!=sum(s.base_events.sum() for s in slots.values()):raise RuntimeError('global actual count mismatch')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);cases=[];plans=[]
        for k in HELD:
            typed,slots,ch,plan=typed_plan(q,src,k,seed,anchor,w);a={'typed':typed,'search_random':local_fork(q,src,k,'search_random',seed,anchor,w),'random':local_fork(q,src,k,'random',seed,anchor,w),'global':global_fork(q,src,k,seed,anchor,w,slots,ch,False),'global_random':global_fork(q,src,k,seed,anchor,w,slots,ch,True)};ticks+=len(a);checks={'local':check_pair(a,'search_random','random'),'global':check_pair(a,'global','global_random')};cases.append(a);plans.append(dict(key=k,plan=plan,zones=[dict(zone=z,options=len(slots[z].options),chosen=slots[z].options[ch[z]]) for z in sorted(slots)],checks=checks))
        pairs=[dict(pair=[i,j],arms={m:pair_stats(cases[i][m],cases[j][m])[0] for m in ARMS}) for i,j in PAIRS];print('global event',seed,device,ph,[(m,sum(x['arms'][m]['bits']>0 for x in pairs),sum(x['arms'][m]['bits']>0 and x['arms'][m]['eq_count'] for x in pairs)) for m in ARMS],flush=True);out.append(dict(phase=ph,pairs=pairs,plans=plans))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,diagnostic_extra_typed_forks=len(HELD)*len(out),phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
