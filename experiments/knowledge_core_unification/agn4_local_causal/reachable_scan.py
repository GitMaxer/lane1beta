"""Actual deterministic 2×32 and 4×64 reachability bounds vs source contrast.
Checks conservative envelope against actual candidate/sham comparator masks;
no additional physical inference passes or threshold changes.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,BranchAdapter,observe_actual,flatten,phase_digest,cmp,metrics
from observe_pre import observe_pre
from conserved_readout import ConservedAdapter
from physical_prediction import predict
from reachability import reachable
PHASES=(1,3,7,13,22,34,55,89,111,144,177,200)
ARMS=('typed','aligned','sham')

def fork(q,src,k,mode,seed,anchor,w,angle=.60):
    a=BranchAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION) if mode=='typed' else ConservedAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,sham=mode=='sham',angle=.60)
    with q.evaluation_context(strict_content=True):
        with observe_pre(q) as (diag,prior):rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
    if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('same-state rollback')
    states={};maxerr=0.
    for b in rows[0]['branches']:
        z=b['zone'];key=(rows[0]['tick'],z);p=prior[key];g=torch.tensor(b['tree_conductance'],dtype=torch.float32);m,_=predict(p,g);actual=diag[key]['margin'];err=float(np.max(abs(actual-m.detach().cpu().numpy())));maxerr=max(maxerr,err)
        if err>2e-5:raise RuntimeError('native comparator mismatch')
        if mode=='typed':states[z]=reachable(p,g,angle=angle)
    return dict(rows=rows,diag=flatten(diag,rows),reach=states,predict_error=maxerr)

def run(seed,root,columns=2,neurons=32,quick=False):
    q=expanded_owner(seed,root) if (columns,neurons)==(2,32) else scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q);history=0;ticks=0;out=[]
    try:
      with q.evaluation_context(strict_content=True):
        for phase in PHASES[:1] if quick else PHASES:
            while history<phase:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
            anchor=phase_digest(q);cases=[];results=[]
            for k in HELD:
                a={m:fork(q,src,k,m,seed,anchor,w) for m in ARMS};ticks+=len(a);bound=a['typed']['reach'];checks={};bs=[]
                for z,b in bound.items():
                    for m in ('aligned','sham'):
                        # Candidate actual comparator must remain inside bound;
                        # no claim if latch/refractory differs (audit separately).
                        row=next(d for key,d in a[m]['diag'].items() if key[1]==z);mm=row['margin'].reshape(-1)
                        if np.any(mm<b['min_margin']-2e-5) or np.any(mm>b['max_margin']+2e-5):raise RuntimeError('actual native margin escaped geometric bound')
                        opened=b['open'];changed=(row['supra'].reshape(-1)!=b['baseline'])&opened
                        if np.any(changed&~(b['up']|b['down'])):raise RuntimeError('actual open comparator change outside reachability bound')
                    bs.append(dict(zone=z,open=int(b['open'].sum()),up=int(b['up'].sum()),down=int(b['down'].sum()),coordinate_range=float(np.max(b['hi']-b['lo']))))
                for m in ('aligned','sham'):
                    r=cmp(a[m],a['typed']);c=r['counts'];
                    if c['positive_matched']!=c['common_slots'] or not r['same_route']:raise RuntimeError('actual dose mismatch')
                    checks[m]=r
                cases.append(a);results.append(dict(key=k,arms={m:{**metrics(v),'predict_error':v['predict_error']} for m,v in a.items()},bounds=bs,comparisons=checks))
            pairs=[]
            for i,j in PAIRS:
                p={m:cmp(cases[i][m],cases[j][m]) for m in ARMS};b1,b2=cases[i]['typed']['reach'],cases[j]['typed']['reach'];
                if set(b1)!=set(b2) or any(not v['same_sensory'] or not v['same_route'] for v in p.values()):raise RuntimeError('same cue role route')
                union=sum(int(((b1[z]['up']|b1[z]['down'])|(b2[z]['up']|b2[z]['down'])).sum()) for z in b1)
                base_equal=p['typed']['counts']['whole_spike_changed']==0
                equal_count={m:bool(p[m]['counts']['whole_spike_changed']>0 and results[i]['arms'][m]['spike_count']==results[j]['arms'][m]['spike_count']) for m in ARMS}
                if base_equal and union<2 and any(equal_count.values()):raise RuntimeError('count-neutral event outside optimistic bound')
                pairs.append(dict(pair=[i,j],arms=p,unique_reachable_cells=union,base_equal=base_equal,possible_count_neutral_upper_bound=bool(not base_equal or union>=2),actual_equal_count=equal_count))
            out.append(dict(prefix_ticks=phase,cases=results,role_pairs=pairs));print('reachable',seed,columns,neurons,phase,'pairs with optimistic >=2 cells',sum(p['possible_count_neutral_upper_bound'] for p in pairs),'actual',sum(p['actual_equal_count']['aligned'] for p in pairs),flush=True)
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
      return dict(seed=seed,columns=columns,neurons=neurons,phases=out,history_ticks=history,actual_ticks=ticks,source_sha=src.table_sha,cue_sha=src.cue_sha,native_weight_sha=w)
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    r=run(a.seed,Path(t),a.columns,a.neurons,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
