"""Equal sum and squared g_tree dose, role-conditioned vs same-angle sham.
Separate experimental readout seam; no SLL, HKB, new physical tics or training.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from phase_scan import owner,Source,_actual_tick,_checkpoint,_native_sha,FIT,HELD,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,observe_actual,flatten,phase_digest,cmp,metrics,PAIRS
from conserved_readout import ConservedAdapter
PHASES=(0,5,21,55,89,144)
ARMS=('stock','typed','redistributed','rotation_sham')

def fork(q,src,k,mode,seed,anchor,w):
    m='stock' if mode=='stock' else 'typed'
    kw=dict(mode=m,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    a=None if mode=='stock' else (ConservedAdapter(q,**kw,sham=mode=='rotation_sham') if mode in ('redistributed','rotation_sham') else BranchAdapter(q,**kw))
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,m,a,learn=False)]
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
                comparison={m:cmp(arms[m],arms['typed']) for m in ARMS[2:]};receipt=[]
                for name,r in comparison.items():
                    c=r['counts'];
                    if not r['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise RuntimeError('unmatched actual contact dose '+name)
                branches={m:{v['zone']:v for v in arms[m]['rows'][0]['branches']} for m in ARMS[1:]}
                for z in branches['typed']:
                    old=branches['typed'][z];a=branches['redistributed'][z];s=branches['rotation_sham'][z]
                    actual={m:next(d for key,d in arms[m]['diag'].items() if key[1]==z)['g_tree'].astype(float) for m in ARMS[1:]}
                    if a['redistribution_angle']!=s['redistribution_angle'] or not np.array_equal(a['native_tree_before_redistribution'],old['tree_conductance']) or not np.array_equal(s['native_tree_before_redistribution'],old['tree_conductance']):raise RuntimeError('unmatched original tree / angle')
                    if any(not np.array_equal(actual[m],np.asarray(branches[m][z]['tree_conductance'])) for m in ARMS[1:]):raise RuntimeError('actual native delivered conductance receipt mismatch')
                    g=actual['typed'];r={m:dict(sum=float(actual[m].sum()),l2=float(np.linalg.norm(actual[m])),delta_norm=float(np.linalg.norm(actual[m]-g))) for m in ARMS[1:]}
                    if abs(r['redistributed']['delta_norm']-r['rotation_sham']['delta_norm'])>2e-6:raise RuntimeError('unmatched angle actual deviation')
                    receipt.append(dict(zone=z,angle=a['redistribution_angle'],norms=r))
                cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},comparisons=comparison,conserved=receipt))
            pairs=[]
            for i,j in PAIRS:pairs.append(dict(pair=[i,j],arms={m:cmp(cases[i][m],cases[j][m]) for m in ARMS}))
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('conserved',seed,centered,phase,'role spike',[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('whole history rollback')
      return dict(seed=seed,centered=centered,c_m=1.,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--centered',type=int,choices=(0,1),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n');r=run(a.seed,bool(a.centered),root);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
