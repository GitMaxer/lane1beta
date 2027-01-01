"""Posthoc actual native MESH propagation of equal-count source-specific spikes.
Read the authoritative ZoneEventFrame.mesh_activity/final_source; no SLL/decoder
call or update. All 4 pairs per previously selected phase, exact native forks.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,flatten,phase_digest,cmp
from observe_pre import observe_pre
from conserved_readout import ConservedAdapter
from neutral_rotation import NeutralAdapter
from replay_count import same_source,distance
from blue_contact_native.upstream.native_adapter import array,digest

class MeshReceipt:
    def finish(self,out):
        frames=tuple(out.zone_event_frames)
        if len(frames)!=1 or frames[0].mesh_activity is None or frames[0].mesh_final_source is None:raise RuntimeError('missing authoritative MESH receipt')
        f=frames[0];a=array(f.mesh_activity);fin=array(f.mesh_final_source);win=array(f.mesh_winner_zones)
        if not np.array_equal(a,array(out.mesh_activity)) or not np.array_equal(a,array(out.combined_spikes)):raise RuntimeError('MESH receipt differs from native output')
        self.mesh=dict(activity=a,final=fin,winners=win,tick=int(f.tick_id))
        return super().finish(out)
class MeshTyped(MeshReceipt,BranchAdapter):pass
class MeshConserved(MeshReceipt,ConservedAdapter):pass
class MeshNeutral(MeshReceipt,NeutralAdapter):pass

def fork(q,src,k,seed,anchor,w,method,sham=False,override=None):
    kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    if method=='typed':a=MeshTyped(q,**kw)
    elif method=='fixed':a=MeshConserved(q,**kw,angle=.60,sham=sham)
    else:a=MeshNeutral(q,**kw,angle=.60,method=method,sham=sham)
    if method!='typed':a.direction_override=override
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            if method not in ('typed','fixed'):a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    if a.mesh['tick']!=rows[0]['tick']:raise RuntimeError('stale MESH')
    return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh),getattr(a,'direction_receipts',None)

def md(a,b):
    x=a['mesh'];y=b['mesh'];u=x['activity'].astype(float);v=y['activity'].astype(float);n=np.linalg.norm(u);m=np.linalg.norm(v);d=float(np.linalg.norm(u-v));nd=float(np.linalg.norm(u/max(n,1e-30)-v/max(m,1e-30)))
    return dict(mesh_exact=bool(np.array_equal(x['activity'],y['activity'])),activity_l2=d,normalized_l2=nd,activity_changed=int(np.count_nonzero(u!=v)),support_changed=int(np.count_nonzero((u!=0)!=(v!=0))),final_source_changed=int(np.count_nonzero(x['final']!=y['final'])),winner_changed=int(np.count_nonzero(x['winners']!=y['winners'])),activity_norms=[float(n),float(m)],mesh_sha=[digest(x['activity']),digest(y['activity'])],spike_hamming=distance(a,b),spike_counts=[a['rows'][0]['spike_count'],b['rows'][0]['spike_count']])

def run(seed,root,columns,neurons,phase,method):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;rows=[]
    try:
      with q.evaluation_context(strict_content=True):
        while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q)
        for i,j in PAIRS:
            a,da=fork(q,src,HELD[i],seed,anchor,w,method);b,db=fork(q,src,HELD[j],seed,anchor,w,method);aa,_=fork(q,src,HELD[i],seed,anchor,w,method,override=db);bb,_=fork(q,src,HELD[j],seed,anchor,w,method,override=da)
            sa,_=fork(q,src,HELD[i],seed,anchor,w,method,sham=True);sb,_=fork(q,src,HELD[j],seed,anchor,w,method,sham=True);ta,_=fork(q,src,HELD[i],seed,anchor,w,'typed');tb,_=fork(q,src,HELD[j],seed,anchor,w,'typed');ticks+=8
            x=same_source(a,aa);y=same_source(b,bb);r=md(a,b);ax=md(aa,b);bx=md(bb,a);counts=[v['rows'][0]['spike_count'] for v in (a,b,aa,bb)];full=bool(r['spike_hamming']>0 and ax['spike_hamming']==0 and bx['spike_hamming']==0 and x['same_angle'] and y['same_angle']);
            rows.append(dict(pair=[i,j],full_direction_swap=full,full_equal_count_swap=bool(full and len(set(counts))==1),counts=counts,actual_role=r,typed=md(ta,tb),sham=md(sa,sb),replay_A_to_B=ax,replay_B_to_A=bx,replay_A_to_A=md(aa,a),replay_B_to_B=md(bb,b),same_source_A=x,same_source_B=y))
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phase=phase,method=method,history_ticks=history,actual_ticks=ticks,posthoc=True,rows=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--phase',type=int,required=True);p.add_argument('--method',choices=('fixed','fixed_count','neutral'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.phase,a.method);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
