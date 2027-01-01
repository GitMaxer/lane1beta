"""Independent native source panel and angle-dose response of AGN-3.
Fixed phases and angle=0.15/0.35/0.60, no adaptive selection or targets.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,CAL,HELD,PAIRS
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,observe_actual,flatten,phase_digest,cmp,metrics
from conserved_readout import ConservedAdapter
PHASES=(1,3,7,13,21,34,55,89,111,144,177,200)
ARMS=('stock','typed','aligned15','sham15','aligned35','sham35','aligned60','sham60')

def fork(q,src,k,mode,seed,anchor,w):
    m='stock' if mode=='stock' else 'typed';kw=dict(mode=m,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    a=None if mode=='stock' else (BranchAdapter(q,**kw) if mode=='typed' else ConservedAdapter(q,**kw,sham=mode.startswith('sham'),angle=int(mode[-2:])/100))
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,m,a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    return dict(rows=rows,diag=flatten(diag,rows))

def check_pair(arms,left,right):
    a,b=arms[left],arms[right];q=cmp(a,b);c=q['counts'];
    if not q['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('dose mismatch')
    rows=[]
    for i,j in zip(a['rows'][0]['branches'],b['rows'][0]['branches'],strict=True):
        if any(i[k]!=j[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha','redistribution_angle')):raise RuntimeError('original tree/dose/angle mismatch')
        x,y=np.asarray(i['tree_conductance'],float),np.asarray(j['tree_conductance'],float);o=np.asarray(i['native_tree_before_redistribution'],float)
        actual_x=next(d['g_tree'] for key,d in a['diag'].items() if key[1]==i['zone']);actual_y=next(d['g_tree'] for key,d in b['diag'].items() if key[1]==j['zone']);
        if not np.array_equal(x,actual_x) or not np.array_equal(y,actual_y):raise RuntimeError('actual native delivery')
        rows.append(dict(zone=i['zone'],angle=i['redistribution_angle'],max_sum_error=max(abs(x.sum()-o.sum()),abs(y.sum()-o.sum())),max_l2_error=max(abs(np.linalg.norm(x)-np.linalg.norm(o)),abs(np.linalg.norm(y)-np.linalg.norm(o))),matched_deviation_error=abs(np.linalg.norm(x-o)-np.linalg.norm(y-o))))
    return dict(comparison=q,conservation=rows)

def run(seed,root,phases=PHASES):
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in phases:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            # Both source-disjoint CAL and HELD cohorts, never chosen by outcomes.
            for k in CAL+HELD:
                arms={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(arms)
                comparison={str(int(a)):check_pair(arms,'aligned'+str(int(a)),'sham'+str(int(a))) for a in (15,35,60)}
                cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},comparisons=comparison))
            pairs=[]
            for offset,cohort in ((0,'cal'),(len(CAL),'held')):
                for i,j in PAIRS:
                    pairs.append(dict(cohort=cohort,pair=[i+offset,j+offset],arms={m:cmp(cases[i+offset][m],cases[j+offset][m]) for m in ARMS}))
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('expanded',seed,phase,'held role spike',[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs if p['cohort']=='held')) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),(1,) if a.quick else PHASES);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
