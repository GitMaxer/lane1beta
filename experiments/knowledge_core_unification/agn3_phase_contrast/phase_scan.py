"""AGN-3: long-history physical susceptibility, existing centered basal ablation.
No receiver, target token, threshold editing, or adaptive timing at inference.
"""
from __future__ import annotations
import argparse,json,tempfile,os
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from blue_contact_native.upstream.native_audit import Source,_actual_tick,_checkpoint,_native_sha,FIT,HELD,CONTACT_BUDGET,DOSE_FRACTION
from blue_contact_native.upstream.native_adapter import BranchAdapter
from agn2_native.actual_agn2 import owner,flatten,compare
from agn2_native.phys_trace import observe_actual
PHASES=(0,1,2,3,5,8,13,21,34,55,89,144)
ARMS=('stock','disabled','flat','typed')
PAIRS=((0,1),(2,3),(4,5))

def phase_digest(q):
    from ziwago.organism.trainer_handoff import _runtime_digests
    return _runtime_digests(q)[0]

def fork(q,src,k,mode,seed,anchor,w):
    a=None if mode=='stock' else BranchAdapter(q,mode=mode,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
    with q.evaluation_context(strict_content=True):
        with observe_actual(q) as diag: rows=[_actual_tick(q,src,k,mode,a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w: raise RuntimeError('same-state rollback')
    return dict(rows=rows,diag=flatten(diag,rows))

def metrics(a):
    c=Counter(); h=[]; g=[]; asp=[]
    for r in a['diag'].values():
        m=r['margin'];opened=(r['refr']<=0)&~r['down']; c['open']+=int(opened.sum());c['negative']+=int((opened&(m<=0)).sum());c['emitted']+=int((r['emitted']!=0).sum());c['plateaux']+=int(r['plateau'].sum());c['down']+=int(r['down'].sum());c['neurons']+=m.size
        h.extend(np.abs(m[opened]).ravel());g.extend(r['g_tree'].ravel());asp.extend(r['energy'].ravel())
    return dict(counts=dict(c),min_open_abs_margin=float(min(h)) if h else None,mean_g_tree=float(np.mean(g)),mean_energy=float(np.mean(asp)),spike_count=a['rows'][0]['spike_count'],load=float(np.mean(a['rows'][0]['observed_load'])))

def cmp(a,b):
    z=compare(a,b); c=z['counts']; v=z['maximum'];
    # Compare complete actual native spike identity, matched dose only in positive arms.
    return dict(counts=c,maximum=v,same_sensory=a['rows'][0]['sensory_sha']==b['rows'][0]['sensory_sha'],same_route=a['rows'][0]['active_experts']==b['rows'][0]['active_experts'])

def run(seed,centered,root,phases=PHASES):
    q=owner(seed,root,1.0);src=Source(q,seed,None);w=_native_sha(q)
    for col in q.moe_cortex.columns: col.dendrite.center_basal_drive=bool(centered)
    out=[]; history=0; ticks=0; initial=_checkpoint(q)
    try:
      with q.evaluation_context(strict_content=True):
        for phase in phases:
            while history<phase:
                _actual_tick(q,src,FIT[history%len(FIT)],'stock'); history+=1;ticks+=1
            anchor=phase_digest(q); cases=[]; results=[]
            for k in HELD[:6]:
                arms={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS}; ticks+=len(arms)
                parity=cmp(arms['stock'],arms['disabled']); p=parity['counts'];mx=parity['maximum']
                if p['whole_spike_changed'] or p['unmatched_slots'] or not parity['same_route'] or any(mx.values()):raise RuntimeError('stock-disabled mismatch')
                pair=cmp(arms['typed'],arms['flat']); a=pair['counts'];
                if a['positive_matched']!=a['common_slots'] or a['unmatched_slots'] or not pair['same_route']:
                    raise RuntimeError('nonmatched physical dose or routing')
                cases.append(arms);results.append(dict(key=k,arms={m:metrics(v) for m,v in arms.items()},typed_vs_flat=pair,stock_disabled_exact=True))
            pairs=[]
            for i,j in PAIRS:
                pairs.append(dict(pair=[i,j],arms={m:cmp(cases[i][m],cases[j][m]) for m in ARMS}))
            if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('phase anchor mutated')
            out.append(dict(prefix_ticks=phase,clock=int(q.chemistry.tick),cases=results,role_pairs=pairs))
            print('phase',seed,centered,phase,'role spike',[(m,sum(p['arms'][m]['counts']['whole_spike_changed']>0 for p in pairs)) for m in ARMS],flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('whole history rollback')
      return dict(seed=seed,centered=centered,c_m=1.,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,native_weight_sha=w)
    finally:q.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--centered',type=int,choices=(0,1),required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n');r=run(a.seed, bool(a.centered),root,(0,1) if a.quick else PHASES);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
