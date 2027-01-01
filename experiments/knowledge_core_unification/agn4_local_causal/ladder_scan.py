"""Fresh actual source/owner comparison fixed/ladder, joint and own gating.
All research arms calculate identical proposal grid, one physical tick each.
Report angle/dose separately; own-gate is not asserted same-angle vs sham.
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
from angle_ladder import LadderAdapter
PHASES=(1,3,7,13,22,34,55,89,111,144,177,200)
ARMS={'typed':('typed',False),'fixed':('fixed',False),'fixed_sham':('fixed',True),'fixed_joint':('fixed_joint',False),'fixed_joint_sham':('fixed_joint',True),'ladder_joint':('ladder_joint',False),'ladder_joint_sham':('ladder_joint',True),'ladder_own':('ladder_own',False),'ladder_own_sham':('ladder_own',True)}
CONTROL_PAIRS=tuple((m,m+'_sham') for m in ('fixed','fixed_joint','ladder_joint','ladder_own'))

def fork(q,src,k,mode,seed,anchor,w):
    method,sham=ARMS[mode];a=LadderAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,method=method,sham=sham)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):
            a.prior=prior;rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    err=0.;cells=0
    for key,v in a.predictions.items():
        actual=diag[key]['margin'];err=max(err,float(np.max(abs(actual-v))));cells+=actual.size
        if np.any((actual>0)!=(v>0)):raise RuntimeError('native comparator mismatch')
    if err>2e-5:raise RuntimeError('predictor drift')
    for r in rows[0]['branches']:
        if r['predicted_count']!=r['spike_count']:raise RuntimeError('actual native count predictor mismatch')
        if method.endswith('joint') or method.endswith('own'):
            if r['predicted_count']!=r['base_count']:raise RuntimeError('count gate escaped')
    return dict(rows=rows,diag=flatten(diag,rows),predict_error=err,predict_cells=cells)

def check(a,b,base,own=False):
    q=cmp(a,b);c=q['counts'];
    if not q['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('actual paired contact mismatch')
    rr=[]
    for i,j,o in zip(a['rows'][0]['branches'],b['rows'][0]['branches'],base['rows'][0]['branches'],strict=True):
        if any(i[k]!=j[k] for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha')) or i['native_tree_before_redistribution']!=o['tree_conductance']:raise RuntimeError('native source/tree mismatch')
        if not own and i['redistribution_angle']!=j['redistribution_angle']:raise RuntimeError('joint angle mismatch')
        x,y=np.asarray(i['tree_conductance'],float),np.asarray(j['tree_conductance'],float);v=np.asarray(o['tree_conductance'],float)
        actual_x=next(d['g_tree'] for key,d in a['diag'].items() if key[1]==i['zone']);actual_y=next(d['g_tree'] for key,d in b['diag'].items() if key[1]==j['zone']);
        if not np.array_equal(x,actual_x) or not np.array_equal(y,actual_y):raise RuntimeError('actual g_tree receipt')
        rr.append(dict(zone=i['zone'],angle=i['redistribution_angle'],fixed_angle=j['redistribution_angle'],max_sum_error=max(abs(x.sum()-v.sum()),abs(y.sum()-v.sum())),max_l2_error=max(abs(np.linalg.norm(x)-np.linalg.norm(v)),abs(np.linalg.norm(y)-np.linalg.norm(v))),matched_deviation_error=abs(np.linalg.norm(x-v)-np.linalg.norm(y-v)),predicted_counts=[i['base_count'],i['predicted_count'],j['predicted_count']],actual_counts=[o['spike_count'],i['spike_count'],j['spike_count']]))
    return dict(comparison=q,conservation=rr)

def run(seed,root,columns=2,neurons=32,quick=False):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in PHASES[:1] if quick else PHASES:
            while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in HELD:
                arms={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(arms)
                comparison={m:check(arms[m],arms[s],arms['typed'],own=m=='ladder_own') for m,s in CONTROL_PAIRS};
                cases.append(arms);results.append(dict(key=k,arms={m:{**metrics(a),'predict_error':a['predict_error'],'predict_cells':a['predict_cells'],'local_predict_compute_ns':sum(r['kernel_ns']+r['predict_ns'] for r in a['rows'][0]['branches']),'local_rotation_ns':sum(r['proposal_ns'] for r in a['rows'][0]['branches']),'chosen_angles':[r['redistribution_angle'] for r in a['rows'][0]['branches']]} for m,a in arms.items()},comparisons=comparison))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS};
                for name,r in p.items():
                    c=r['counts'];
                    if not r['same_sensory'] or not r['same_route'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('same cue role match')
                pairs.append(dict(pair=[i,j],arms=p))
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('ladder',seed,columns,neurons,phase,[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),a.columns,a.neurons,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
