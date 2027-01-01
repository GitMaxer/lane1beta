"""Causal counterfactual: substitute only previously observed physical source
orientation at fixed owner, actual typed contact, clock and state. No target
label or hidden source ID used to generate spikes. Native count gate remains.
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
from mesh_replay import MeshTyped,md
from causal_swap_search import SearchAdapter
from expanded_scan import check_pair
from contact_scan import pair_stats
PHASES=(1,7,22,34,144)

def fork(q,src,k,seed,anchor,w,mode='search',override=None):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if mode=='typed' else SearchAdapter(q,**kw,mix=.5,control='random',sham=mode=='sham');
 if mode!='typed':a.direction_override=override
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
        if mode!='typed':a.prior=prior
        rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 if isinstance(a,SearchAdapter):
    for key,(e,m) in a.predictions.items():
        if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('predicted event mismatch')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh),getattr(a,'direction_receipts',None)

def validate(a,b):
 x,y=a['rows'][0],b['rows'][0];
 if x['sensory_sha']!=y['sensory_sha'] or x['geometry_sha']!=y['geometry_sha'] or x['active_experts']!=y['active_experts']:raise RuntimeError('replay source mismatch')
 same_angle=True
 for p,q in zip(x['branches'],y['branches'],strict=True):
    if any(p[k]!=q[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha')):raise RuntimeError('replay input mismatch')
    same_angle &= p['redistribution_angle']==q['redistribution_angle']
 return same_angle

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);pairs=[]
        for i,j in PAIRS:
            a,da=fork(q,src,HELD[i],seed,anchor,w);b,db=fork(q,src,HELD[j],seed,anchor,w);aa,_=fork(q,src,HELD[i],seed,anchor,w,override=db);bb,_=fork(q,src,HELD[j],seed,anchor,w,override=da)
            sa,_=fork(q,src,HELD[i],seed,anchor,w,'sham');sb,_=fork(q,src,HELD[j],seed,anchor,w,'sham');ta,_=fork(q,src,HELD[i],seed,anchor,w,'typed');tb,_=fork(q,src,HELD[j],seed,anchor,w,'typed');ticks+=8
            x=validate(a,aa);y=validate(b,bb);r=md(a,b);ax=md(aa,b);bx=md(bb,a);aorig=md(aa,a);borig=md(bb,b);counts=[v['rows'][0]['spike_count'] for v in (a,b,aa,bb)];full=bool(r['spike_hamming']>0 and ax['spike_hamming']==0 and bx['spike_hamming']==0);same_count=len(set(counts))==1;closer=bool(r['spike_hamming']>0 and ax['spike_hamming']<aorig['spike_hamming'] and bx['spike_hamming']<borig['spike_hamming'])
            pairs.append(dict(pair=[i,j],full_direction_swap=full,full_equal_count_same_angle_swap=bool(full and same_count and x and y),full_equal_count_swap=bool(full and same_count),closer_both=closer,same_angle=[x,y],counts=counts,actual_role=r,typed=md(ta,tb),sham=md(sa,sb),replay_A_to_B=ax,replay_B_to_A=bx,replay_A_to_A=aorig,replay_B_to_B=borig))
        print('search replay',seed,ph,sum(r['actual_role']['spike_hamming']>0 for r in pairs),sum(r['full_equal_count_same_angle_swap'] for r in pairs),flush=True);out.append(dict(phase=ph,pairs=pairs))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
