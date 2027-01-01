"""Post-hoc causal localization, NOT a discovery/heldout significance test.
Replay the other role's measured local alpha·delta only; native source,
contacts, tree state, total/squared conductance and real clock remain fixed.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from phase_scan import owner,Source,_actual_tick,_checkpoint,_native_sha,FIT,HELD,CONTACT_BUDGET,DOSE_FRACTION,observe_actual,flatten,phase_digest,cmp,PAIRS
from conserved_readout import ConservedAdapter
PHASES=(89,144)

def fork(q,src,k,seed,anchor,w,override=None):
    a=ConservedAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    a.direction_override=override
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same state rollback')
    return dict(rows=rows,diag=flatten(diag,rows)),a.direction_receipts

def same_source(a,b):
    x=a['rows'][0];y=b['rows'][0];r=cmp(a,b)
    if not r['same_sensory'] or not r['same_route'] or r['counts']['positive_matched']!=r['counts']['common_slots']:raise RuntimeError('replay unmatched source')
    errors=[]
    for i,j in zip(x['branches'],y['branches'],strict=True):
        if any(i[k]!=j[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferen'+'t_sha')) or i['redistribution_angle']!=j['redistribution_angle']:raise RuntimeError('replay native source, correction or angle changed')
        u=np.asarray(i['tree_conductance'],float);v=np.asarray(j['tree_conductance'],float);errors.append([abs(u.sum()-v.sum()),abs(np.linalg.norm(u)-np.linalg.norm(v)),abs(i['redistribution_delta_norm']-j['redistribution_delta_norm'])])
    return dict(comparison=r,max_errors=np.max(errors,axis=0).tolist())
def distance(a,b):return int(np.count_nonzero(np.asarray(a['rows'][0]['spikes'])!=np.asarray(b['rows'][0]['spikes'])))

def run(seed,root):
    q=owner(seed,root,1.);src=Source(q,seed,None);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in PHASES:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q)
            for i,j in PAIRS:
                a,da=fork(q,src,HELD[i],seed,anchor,w);b,db=fork(q,src,HELD[j],seed,anchor,w)
                aa,_=fork(q,src,HELD[i],seed,anchor,w,db);bb,_=fork(q,src,HELD[j],seed,anchor,w,da);ticks+=4
                x=same_source(a,aa);y=same_source(b,bb);d=distance(a,b)
                out.append(dict(prefix_ticks=phase,pair=[i,j],original_role_distance=d,original_A_to_replayed_A=distance(a,aa),original_B_to_replayed_B=distance(b,bb),replayed_A_to_original_B=distance(aa,b),replayed_B_to_original_A=distance(bb,a),full_direction_swap=bool(d>0 and distance(aa,b)==0 and distance(bb,a)==0),same_source_A=x,same_source_B=y))
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,history_ticks=history,actual_ticks=ticks,posthoc=True,rows=out)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n');r=run(a.seed,root);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
