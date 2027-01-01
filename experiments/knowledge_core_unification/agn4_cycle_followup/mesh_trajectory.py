"""Posthoc propagation through ordinary subsequent physical presentations.
First tick only AGN readout; subsequent 8 real stock-equivalent disabled reads
with identical cue sequence. No extra reads of one token, no MESH/SLL writes.
Measure actual spiking and recurrent population trajectories, direction replay
while native source stays fixed. Selected owners/phases are diagnostics only.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest
from observe_pre import observe_pre
from mesh_replay import MeshTyped,MeshConserved,MeshNeutral,md
from blue_contact_native.upstream.native_adapter import digest
from replay_count import same_source

CONTINUATION=tuple(FIT[(i+2)%len(FIT)] for i in range(8))

def mesh_weights(q):
    m=q.moe_cortex.synaptic_mesh;return tuple(digest(getattr(m,n)) for n in ('zone_targets','zone_connection_weights','recurrent_targets','recurrent_connection_weights'))

def fork(q,src,k,seed,anchor,w,mw,method,sham=False,override=None):
    kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    if method=='typed':a=MeshTyped(q,**kw)
    elif method=='fixed':a=MeshConserved(q,**kw,angle=.60,sham=sham)
    else:a=MeshNeutral(q,**kw,angle=.60,method=method,sham=sham)
    if method!='typed':a.direction_override=override
    seq=[]
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            if method not in ('typed','fixed'):a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
        seq.append(dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh))
        for cue in CONTINUATION:
            d=MeshTyped(q,mode='disabled',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
            row=_actual_tick(q,src,cue,'disabled',d,learn=False)
            if d.mesh['tick']!=row['tick']:raise RuntimeError('stale continuation MESH receipt')
            seq.append(dict(rows=[row],mesh=d.mesh))
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('native read-only weight changed inside trajectory')
    if phase_digest(q)!=anchor or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('whole trajectory rollback')
    return seq,getattr(a,'direction_receipts',None)

def compare_seq(a,b):
    if len(a)!=len(b):raise ValueError('trajectory length')
    rows=[]
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        if x['rows'][0]['tick']!=y['rows'][0]['tick'] or x['rows'][0]['sensory_sha']!=y['rows'][0]['sensory_sha']:raise RuntimeError('causal input/clock mismatch')
        z=md(x,y);z.update(offset=i,same_route=x['rows'][0]['active_experts']==y['rows'][0]['active_experts']);rows.append(z)
    return rows

def run(seed,root,columns,neurons,phase,method):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);mw=mesh_weights(q);initial=_checkpoint(q);history=0;ticks=0;rows=[]
    try:
      with q.evaluation_context(strict_content=True):
        while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q)
        for i,j in PAIRS:
            a,da=fork(q,src,HELD[i],seed,anchor,w,mw,method);b,db=fork(q,src,HELD[j],seed,anchor,w,mw,method);aa,_=fork(q,src,HELD[i],seed,anchor,w,mw,method,override=db);bb,_=fork(q,src,HELD[j],seed,anchor,w,mw,method,override=da)
            sa,_=fork(q,src,HELD[i],seed,anchor,w,mw,method,sham=True);sb,_=fork(q,src,HELD[j],seed,anchor,w,mw,method,sham=True);ta,_=fork(q,src,HELD[i],seed,anchor,w,mw,'typed');tb,_=fork(q,src,HELD[j],seed,anchor,w,mw,'typed');ticks+=8*(1+len(CONTINUATION))
            x=same_source(a[0],aa[0]);y=same_source(b[0],bb[0]);role=compare_seq(a,b);ab=compare_seq(aa,b);ba=compare_seq(bb,a);counts=[v[0]['rows'][0]['spike_count'] for v in (a,b,aa,bb)];full=bool(role[0]['spike_hamming']>0 and ab[0]['spike_hamming']==0 and ba[0]['spike_hamming']==0 and x['same_angle'] and y['same_angle']);
            rows.append(dict(pair=[i,j],full_equal_count_initial_swap=bool(full and len(set(counts))==1),initial_counts=counts,actual_role=role,typed=compare_seq(ta,tb),sham=compare_seq(sa,sb),replay_A_to_B=ab,replay_B_to_A=ba,replay_A_to_A=compare_seq(aa,a),replay_B_to_B=compare_seq(bb,b),same_source_A=x,same_source_B=y))
            print('traj',seed,method,phase,i,j,'initial',role[0]['spike_hamming'],'end',role[-1]['spike_hamming'],'mesh_end',role[-1]['normalized_l2'],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phase=phase,method=method,history_ticks=history,actual_ticks=ticks,posthoc=True,continuation_cues=CONTINUATION,rows=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--phase',type=int,required=True);p.add_argument('--method',choices=('fixed','fixed_count','neutral'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.phase,a.method);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
