"""Posthoc equal-count causal direction replay, all 4 role pairs in each
selected naturally reached phase/owner. No claim independent discovery.
Keep actual source, contact delta, original tree, native state and angle fixed
when matched. If admission changes, report nonqualified rather than force.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest,cmp,metrics
from observe_pre import observe_pre
from conserved_readout import ConservedAdapter
from neutral_rotation import NeutralAdapter

def fork(q,src,k,seed,anchor,w,method,override=None):
    kw=dict(mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,angle=.60)
    a=ConservedAdapter(q,**kw) if method=='fixed' else NeutralAdapter(q,**kw,method=method)
    a.direction_override=override
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            if method!='fixed':a.prior=prior
            rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('replay rollback')
    return dict(rows=rows,diag=flatten(diag,rows)),a.direction_receipts

def distance(a,b):return int(np.count_nonzero(np.asarray(a['rows'][0]['spikes'])!=np.asarray(b['rows'][0]['spikes'])))
def same_source(a,b):
    r=cmp(a,b);c=r['counts'];
    if not r['same_sensory'] or not r['same_route'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('replay source mismatch')
    errors=[];angles=True
    for i,j in zip(a['rows'][0]['branches'],b['rows'][0]['branches'],strict=True):
        if any(i[k]!=j[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha')):raise RuntimeError('replay native source mismatch')
        angles&=i['redistribution_angle']==j['redistribution_angle'];x=np.asarray(i['tree_conductance'],float);y=np.asarray(j['tree_conductance'],float);errors.append([abs(x.sum()-y.sum()),abs(np.linalg.norm(x)-np.linalg.norm(y)),abs(i['redistribution_delta_norm']-j['redistribution_delta_norm'])])
    return dict(same_angle=angles,max_errors=np.max(errors,axis=0).tolist(),comparison=r)
def run(seed,root,columns,neurons,phase,method):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;rows=[]
    try:
      with q.evaluation_context(strict_content=True):
        while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q)
        for i,j in PAIRS:
            a,da=fork(q,src,HELD[i],seed,anchor,w,method);b,db=fork(q,src,HELD[j],seed,anchor,w,method);aa,_=fork(q,src,HELD[i],seed,anchor,w,method,db);bb,_=fork(q,src,HELD[j],seed,anchor,w,method,da);ticks+=4
            x=same_source(a,aa);y=same_source(b,bb);z=distance(a,b);counts=[v['rows'][0]['spike_count'] for v in (a,b,aa,bb)];full=bool(z>0 and distance(aa,b)==0 and distance(bb,a)==0 and x['same_angle'] and y['same_angle'])
            rows.append(dict(pair=[i,j],original_role_distance=z,counts=counts,original_A_to_replayed_A=distance(a,aa),original_B_to_replayed_B=distance(b,bb),replayed_A_to_original_B=distance(aa,b),replayed_B_to_original_A=distance(bb,a),full_direction_swap=full,full_equal_count_swap=bool(full and len(set(counts))==1),same_source_A=x,same_source_B=y))
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phase=phase,method=method,history_ticks=history,actual_ticks=ticks,posthoc=True,rows=rows)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--phase',type=int,required=True);p.add_argument('--method',choices=('fixed','fixed_count','neutral'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.phase,a.method);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
