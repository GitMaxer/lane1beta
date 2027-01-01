"""Native phase-matched evaluation of local angular orientation and sham."""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from phase_scan import owner,Source,_actual_tick,_checkpoint,_native_sha,FIT,HELD,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,observe_actual,flatten,phase_digest,cmp,metrics,PAIRS
from contact_orientation import OrientedChart
PHASES=(0,5,21,55,89,144)
ARMS=('stock','flat','typed','aligned','angle_sham')

def fork(q,src,k,mode,seed,anchor,w):
    native_mode='typed' if mode in ('aligned','angle_sham') else mode
    a=None if mode=='stock' else BranchAdapter(q,mode=native_mode,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    if mode in ('aligned','angle_sham'):
        a.chart=tuple(OrientedChart(ch,c.dendrite.w_syn.detach().cpu().numpy(),seed+8000+i,mode=='angle_sham') for i,(ch,c) in enumerate(zip(a.chart,q.moe_cortex.columns)))
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,native_mode,a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    return dict(rows=rows,diag=flatten(diag,rows))

def run(seed,centered,root):
    q=owner(seed,root,1.);src=Source(q,seed,None);w=_native_sha(q)
    for col in q.moe_cortex.columns:col.dendrite.center_basal_drive=bool(centered)
    initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in PHASES:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in HELD[:6]:
                arms={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(arms)
                comparison={m:cmp(arms[m],arms['typed']) for m in ('flat','aligned','angle_sham')}
                for name,r in comparison.items():
                    c=r['counts'];
                    if not r['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('unmatched actual dose '+name)
                # Actual local branch correction, measured via delivered contact receipt.
                corrections={m:[] for m in ARMS[1:]}
                for m in corrections:
                    for row in arms[m]['rows'][0]['branches']:
                        d=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);corrections[m].append(dict(zone=row['zone'],norm=float(np.linalg.norm(d)),contacts=row['delivered_contacts']))
                for m in ('aligned','angle_sham'):
                    if [a['contacts'] for a in corrections[m]]!=[a['contacts'] for a in corrections['typed']]:raise RuntimeError('actual support count changed')
                cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},comparisons=comparison,raw_local=corrections))
            pairs=[]
            for i,j in PAIRS:pairs.append(dict(pair=[i,j],arms={m:cmp(cases[i][m],cases[j][m]) for m in ARMS}))
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('orientation',seed,centered,phase,'role spike',[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('whole history rollback')
      return dict(seed=seed,centered=centered,c_m=1.,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--centered',type=int,choices=(0,1),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n');r=run(a.seed,bool(a.centered),root);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
