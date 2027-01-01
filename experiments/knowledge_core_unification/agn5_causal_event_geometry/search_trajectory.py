"""Posthoc actual native MESH propagation of AGN-5 matched-count events.
Only first ordinary physical tick uses candidate. Eight later ordinary
presentations follow same cue sequence with disabled adapter, no MESH/SLL
weight changes. All 4 pairs per previously observed positive phase.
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
from mesh_trajectory import compare_seq,mesh_weights,CONTINUATION
from causal_swap_search import SearchAdapter
from search_replay import validate

def fork(q,src,k,seed,anchor,w,mw,mode='search',override=None):
 kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
 a=MeshTyped(q,**kw) if mode=='typed' else SearchAdapter(q,**kw,mix=.5,control='random',sham=mode=='sham');
 if mode!='typed':a.direction_override=override
 seq=[]
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
      if mode!='typed':a.prior=prior
      rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if isinstance(a,SearchAdapter):
      for key,(e,m) in a.predictions.items():
        if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('predicted event mismatch')
    seq.append(dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh))
    for cue in CONTINUATION:
      d=MeshTyped(q,mode='disabled',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION);row=_actual_tick(q,src,cue,'disabled',d,learn=False)
      if d.mesh['tick']!=row['tick']:raise RuntimeError('stale continuation')
      seq.append(dict(rows=[row],mesh=d.mesh))
    if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('trajectory weights changed')
 if phase_digest(q)!=anchor or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('trajectory rollback drift')
 return seq,getattr(a,'direction_receipts',None)

def run(seed,root,columns,neurons,device,phase):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q);ticks=history=0;out=[]
 try:
    with q.evaluation_context(strict_content=True):
      while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
      anchor=phase_digest(q)
      for i,j in PAIRS:
            a,da=fork(q,src,HELD[i],seed,anchor,w,mw);b,db=fork(q,src,HELD[j],seed,anchor,w,mw);aa,_=fork(q,src,HELD[i],seed,anchor,w,mw,override=db);bb,_=fork(q,src,HELD[j],seed,anchor,w,mw,override=da)
            sa,_=fork(q,src,HELD[i],seed,anchor,w,mw,'sham');sb,_=fork(q,src,HELD[j],seed,anchor,w,mw,'sham');ta,_=fork(q,src,HELD[i],seed,anchor,w,mw,'typed');tb,_=fork(q,src,HELD[j],seed,anchor,w,mw,'typed');ticks+=8*(1+len(CONTINUATION))
            same=[validate(a[0],aa[0]),validate(b[0],bb[0])];r=compare_seq(a,b);ax=compare_seq(aa,b);bx=compare_seq(bb,a);counts=[v[0]['rows'][0]['spike_count'] for v in (a,b,aa,bb)];full=bool(r[0]['spike_hamming']>0 and ax[0]['spike_hamming']==0 and bx[0]['spike_hamming']==0 and len(set(counts))==1)
            out.append(dict(pair=[i,j],full_equal_count_initial_swap=full,strict_equal_angle=bool(full and all(same)),same_angle=same,counts=counts,actual_role=r,typed=compare_seq(ta,tb),sham=compare_seq(sa,sb),replay_A_to_B=ax,replay_B_to_A=bx,replay_A_to_A=compare_seq(aa,a),replay_B_to_B=compare_seq(bb,b)))
            print('traj search',seed,phase,i,j,full,same,r[0]['spike_hamming'],r[-1]['normalized_l2'],flush=True)
    if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,phase=phase,posthoc=True,continuation_cues=CONTINUATION,rows=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--phase',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.phase);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
