"""Detached actual native MESH recurrence mediation audit. Reproduce each
returned physical Mesh frame bit-exact in an isolated native component copy;
then replace only B's previous population_state by A's before the same B input.
No change to the actual live Flat/MESH or decoder, no extra physical pass.
"""
from __future__ import annotations
import argparse,copy,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,phase_digest
from observe_pre import observe_pre
from mesh_replay import MeshTyped,MeshConserved,MeshNeutral
from mesh_trajectory import CONTINUATION,mesh_weights

class Capture:
    def finish(self,out):
        f=out.zone_event_frames[0]
        self.frame=dict(spikes=f.spikes_by_zone.detach().clone(),zone_weights=f.zone_weights.detach().clone(),chemistry=copy.deepcopy(f.chemistry),prediction_error=f.prediction_error_by_zone.detach().clone(),tick=int(f.tick_id),mesh=f.mesh_activity.detach().clone(),final=f.mesh_final_source.detach().clone())
        return super().finish(out)
class T(Capture,MeshTyped):pass
class C(Capture,MeshConserved):pass
class N(Capture,MeshNeutral):pass

def fork(q,src,k,seed,anchor,w,mw,method):
    kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION);a=C(q,**kw,angle=.60) if method=='fixed' else N(q,**kw,angle=.60,method=method)
    frames=[]
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            if method!='fixed':a.prior=prior
            _actual_tick(q,src,k,'typed',a,learn=False)
        frames.append(a.frame)
        for cue in CONTINUATION:
            d=T(q,mode='disabled',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION);_actual_tick(q,src,cue,'disabled',d,learn=False);frames.append(d.frame)
        if _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('live native weights changed')
    if phase_digest(q)!=anchor or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('rollback')
    return frames

def advance(m,f):
    return m.integrate(f['spikes'],f['zone_weights'],f['chemistry'],f['tick'],capture_eligibility=False,prediction_error_by_zone=f['prediction_error'],enable_ne_surprise_gain=True)

def distance(x,y):
    x=x.detach().cpu().double();y=y.detach().cpu().double();d=float(torch.linalg.vector_norm(x-y));u=float(torch.linalg.vector_norm(x));v=float(torch.linalg.vector_norm(y));return d,float(torch.linalg.vector_norm(x/max(u,1e-30)-y/max(v,1e-30)))

def replay(initial,fa,fb):
    a=copy.deepcopy(initial);b=copy.deepcopy(initial);rows=[];steps=0
    for i,(x,y) in enumerate(zip(fa,fb,strict=True)):
        cf=copy.deepcopy(b);cf.population_state=a.population_state.detach().clone()
        pa=advance(a,x);pb=advance(b,y);pc=advance(cf,y);steps+=3
        if not torch.equal(pa.activity,x['mesh']) or not torch.equal(pb.activity,y['mesh']) or not torch.equal(pa.final_source,x['final']) or not torch.equal(pb.final_source,y['final']):raise RuntimeError('detached actual native MESH replay not exact')
        old,oldn=distance(pa.activity,pb.activity);new,newn=distance(pa.activity,pc.activity)
        rows.append(dict(offset=i,actual_l2=old,actual_normalized=oldn,equalized_recurrence_l2=new,equalized_recurrence_normalized=newn,exact_after_equalization=torch.equal(pa.activity,pc.activity),spike_hamming=int(torch.count_nonzero(x['spikes']!=y['spikes'])),spike_counts=[int(torch.count_nonzero(x['spikes'])),int(torch.count_nonzero(y['spikes']))]))
    return rows,steps

def run(seed,root,columns,neurons,phase,method):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);mw=mesh_weights(q);initial=_checkpoint(q);history=0;ticks=0;components=0;rows=[]
    try:
      with q.evaluation_context(strict_content=True):
        while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);m0=copy.deepcopy(q.moe_cortex.synaptic_mesh)
        for i,j in PAIRS:
            a=fork(q,src,HELD[i],seed,anchor,w,mw,method);b=fork(q,src,HELD[j],seed,anchor,w,mw,method);ticks+=2*(1+len(CONTINUATION));r,n=replay(m0,a,b);components+=n;rows.append(dict(pair=[i,j],initial_equal_count_difference=bool(r[0]['spike_hamming']>0 and r[0]['spike_counts'][0]==r[0]['spike_counts'][1]),trajectory=r));print('mesh mediation',seed,method,phase,i,j,'initial spikes',r[0]['spike_hamming'],'end actual/equalized',r[-1]['actual_normalized'],r[-1]['equalized_recurrence_normalized'],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phase=phase,method=method,history_ticks=history,actual_ticks=ticks,component_steps=components,posthoc=True,rows=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--phase',type=int,required=True);p.add_argument('--method',choices=('fixed','fixed_count','neutral'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.phase,a.method);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
