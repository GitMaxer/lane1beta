"""Same-state calibration fork then coordinated total-count candidate/sham.
Compare local joint ladder against global plan, matched actual native contacts,
local g_tree conservation, exact actual predicted counts. Research-only because
native sequential columns need read-only staging before runtime implementation.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,flatten,phase_digest,cmp,metrics
from observe_pre import observe_pre
from ladder_scan import fork as local_fork,check
from global_count_plan import make_slot,choose_joint,PlannedAdapter
PHASES=(1,3,7,13,22,34,55,89,111,144,177,200)
ARMS=('typed','fixed','fixed_sham','ladder_joint','ladder_joint_sham','global','global_sham')

def typed_plan(q,src,k,seed,anchor,w):
    a=BranchAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
        slots={}
        for b in rows[0]['branches']:
            z=b['zone'];key=(rows[0]['tick'],z);p=prior[key];g=torch.tensor(b['tree_conductance']);delta=np.asarray(b['presented_raw_projection'])-np.asarray(b['base_raw_projection']);sp=make_slot(p,g,delta,q.moe_cortex.columns[z].dendrite.alpha.detach().cpu().numpy(),z,seed+2000)
            if sp.base_count!=b['spike_count'] or not np.array_equal(sp.base_margin,diag[key]['margin']):raise RuntimeError('typed antecedent prediction mismatch')
            slots[z]=sp
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('typed rollback')
    ids=sorted(slots);path,val,nstates=choose_joint([slots[z].options for z in ids]);choices=dict(zip(ids,path));return dict(rows=rows,diag=flatten(diag,rows)),slots,choices,val,nstates

def global_fork(q,src,k,seed,anchor,w,slots,choices,sham):
    a=PlannedAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,slots=slots,choices=choices,sham=sham)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):a.prior=prior;rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('global rollback')
    if any(not np.array_equal(v,diag[key]['margin']) for key,v in a.predictions.items()):raise RuntimeError('global actual prediction mismatch')
    if any(b['predicted_count']!=b['spike_count'] for b in rows[0]['branches']) or rows[0]['spike_count']!=sum(s.base_count for s in slots.values()):raise RuntimeError('global actual count mismatch')
    return dict(rows=rows,diag=flatten(diag,rows))

def run(seed,root,columns=2,neurons=32,quick=False):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for ph in PHASES[:1] if quick else PHASES:
            while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in HELD:
                typed,slots,choices,val,nstates=typed_plan(q,src,k,seed,anchor,w);arms={'typed':typed}
                for m in ARMS[1:-2]:arms[m]=local_fork(q,src,k,m,seed,anchor,w)
                arms['global']=global_fork(q,src,k,seed,anchor,w,slots,choices,False);arms['global_sham']=global_fork(q,src,k,seed,anchor,w,slots,choices,True);ticks+=len(arms)
                comp={m:check(arms[m],arms[m+'_sham'],typed) for m in ('fixed','ladder_joint','global')}
                cc=dict(total_angle=val,states=nstates,zone_counts=[dict(zone=z,base=s.base_count,candidate=s.candidate_counts[choices[z]],sham=s.sham_counts[choices[z]],angle=s.angles[choices[z]]) for z,s in slots.items()]);cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},comparisons=comp,plan=cc))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS}
                if any(not r['same_sensory'] or not r['same_route'] or r['counts']['positive_matched']!=r['counts']['common_slots'] for r in p.values()):raise RuntimeError('same cue role match')
                pairs.append(dict(pair=[i,j],arms=p))
            out.append(dict(prefix_ticks=ph,cases=results,role_pairs=pairs));print('global',seed,columns,neurons,ph,[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
