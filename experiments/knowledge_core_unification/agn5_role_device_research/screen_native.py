"""Same actual native source/clock/weights: full search versus screened search.
Require bitwise equality of actual delivered g_tree, spikes, MESH and final
source. Measured physical timing includes all research tracing; not claimed
as deployed speed. Current source receipt only, no extra physical read.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource,FIT,HELD,PAIRS
from scaled_owner import scaled_owner
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,flatten,phase_digest
from observe_pre import observe_pre
from causal_swap_search import SearchAdapter
from screened_search import screened
from contact_scan import pair_stats
PHASES=(1,3,7,22,34,89,144,200)

def fork(q,src,k,seed,anchor,w,fast,sham):
 a=SearchAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION,mix=.5,control='random',sham=sham,selector=screened if fast else None)
 with q.evaluation_context(strict_content=True):
    with observe_pre(q) as (diag,prior):
        a.prior=prior;rows=[_actual_tick(q,src,k,'typed',a,learn=False)]
 if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('physical rollback drift')
 for key,(e,m) in a.predictions.items():
    if not np.array_equal(e.reshape(diag[key]['emitted'].shape),diag[key]['emitted']!=0):raise RuntimeError('event prediction mismatch')
 return dict(rows=rows,diag=flatten(diag,rows),mesh=a.mesh)

def compare(a,b):
 x,y=a['rows'][0],b['rows'][0];
 for k in ('sensory_sha','geometry_sha','active_experts','spikes','spike_count','observed_load'):
    if x[k]!=y[k]:raise RuntimeError('native screen output parity '+k)
 for k in ('activity','final','winners'):
    if not np.array_equal(a['mesh'][k],b['mesh'][k]):raise RuntimeError('native MESH parity '+k)
 local=[]
 for p,q in zip(x['branches'],y['branches'],strict=True):
    for k in ('zone','delivered','native_tree_before_redistribution','source','afferent_sha','redistribution_angle','tree_conductance','soma_spikes'):
        if p[k]!=q[k]:raise RuntimeError('native screen contact parity '+k)
    if p['search']['index']!=q['search']['index']:raise RuntimeError('screen decision parity')
    local.append(dict(zone=p['zone'],screen_skipped=q['search']['screen_skipped'],base_count=p['search']['base_count'],predicted_bits=p['search']['predicted_bits'],math_ns_full=p['math_ns'],math_ns_screen=q['math_ns']))
 return dict(exact=True,physical_ns_full=x['physical_ns'],physical_ns_screen=y['physical_ns'],local=local)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;out=[];rg=np.random.default_rng(seed)
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);rows=[];cases=[]
        for k in HELD:
            a={}
            for fast,sham in rg.permutation(np.array([[0,0],[1,0],[0,1],[1,1]])):
                a[(int(fast),int(sham))]=fork(q,src,k,seed,anchor,w,bool(fast),bool(sham));ticks+=1
            for s in (0,1):rows.append(dict(key=k,sham=bool(s),**compare(a[(0,s)],a[(1,s)])))
            cases.append(a)
        pairs=[dict(pair=[i,j],arms={'full':pair_stats(cases[i][(0,0)],cases[j][(0,0)])[0],'sham':pair_stats(cases[i][(0,1)],cases[j][(0,1)])[0]}) for i,j in PAIRS]
        print('native screen',seed,device,ph,len(rows),sum(v['screen_skipped'] for r in rows for v in r['local']),flush=True);out.append(dict(phase=ph,checks=rows,pairs=pairs))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,torch_version=torch.__version__,phases=out)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
