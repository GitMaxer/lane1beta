"""Actual antecedent captures, then detached exact-search equivalence and
CPU/GPU latency comparison with synchronized timing. No extra physical ticks
for mathematical proposals; all state, source and weights remain frozen.
"""
from __future__ import annotations
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from source_panel import ExpandedSource,FIT,HELD
from phase_scan import _actual_tick,_checkpoint,_native_sha,CONTACT_BUDGET,DOSE_FRACTION,phase_digest
from observe_pre import observe_pre
from blue_contact_native.upstream.native_adapter import BranchAdapter,array
from contact_readout import direction
from causal_swap_search import local_choices,ANGLES,K
from screened_search import screened,screen
PHASES=(1,3,7,13,22,34,89,144,200)

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=False);q.to(device);dev=str(q.moe_cortex.columns[0].pyr.v_s.device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);ticks=history=0;rows=[];rng=np.random.default_rng(seed)
 def sync():
    if device=='cuda':torch.cuda.synchronize()
 try:
    with q.evaluation_context(strict_content=True):
      for ph in PHASES[:1] if quick else PHASES:
        while history<ph:_actual_tick(q,src,FIT[history%len(FIT)],'stock');history+=1;ticks+=1
        anchor=phase_digest(q);states=[]
        for k in HELD[:2] if quick else HELD:
            a=BranchAdapter(q,mode='typed',seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
            with q.evaluation_context(strict_content=True):
              with observe_pre(q) as (diag,prior):r=_actual_tick(q,src,k,'typed',a,learn=False)
              for b in r['branches']:
                z=b['zone'];p=prior[(r['tick'],z)];g=torch.as_tensor(np.asarray(b['tree_conductance']),dtype=torch.float32,device=device);delta=np.asarray(b['presented_raw_projection'])-np.asarray(b['base_raw_projection']);alpha=array(q.moe_cortex.columns[z].dendrite.alpha).astype(float);ct=np.asarray(b['delivered'],float);ff=array(q.moe_cortex.columns[z].w_ff.w_slow).astype(float);d=direction(alpha,delta,ff,ct,.5);states.append((p,g,d,z,k))
            ticks+=1
            if phase_digest(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('capture rollback')
        results=[]
        for p,g,d,z,k in states:
            # warm up both implementations, then randomized order timings.
            args=(p,g,d,seed+11000+z,'random');a=local_choices(*args);b=screened(*args)
            if any(not np.array_equal(a[i],b[i]) for i in range(6)) or any(a[6][i]['index']!=b[6][i]['index'] for i in (0,1)):raise RuntimeError('screen decision mismatch')
            td=[];ts=[]
            for _ in range(3):
                for j in rng.permutation(2):
                    sync();t=time.perf_counter_ns();(local_choices if j==0 else screened)(*args);sync();elapsed=time.perf_counter_ns()-t;(td if j==0 else ts).append(elapsed)
            results.append(dict(zone=z,key=k,screen_skipped=b[6][0]['screen_skipped'],screen_reach=b[6][0]['screen_reach'],screen_reason=b[6][0]['screen_reason'],selected=a[6][0]['index'],math_evals_full=2*(1+len(ANGLES)*K)+1,math_evals_screened=3 if b[6][0]['screen_skipped'] else 2*(1+len(ANGLES)*K)+1+b[6][0]['screen_evals'],direct_ns=float(np.median(td)),screened_ns=float(np.median(ts)),exact=True))
        print('screen',seed,device,ph,len(results),sum(r['screen_skipped'] for r in results),flush=True);rows.append(dict(phase=ph,states=results))
    if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('history rollback')
    return dict(seed=seed,actual_ticks=ticks,history=history,columns=columns,neurons=neurons,device=dev,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,torch_version=torch.__version__,phases=rows)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=2);p.add_argument('--neurons',type=int,default=32);p.add_argument('--device',default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--short',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.short:PHASES=(1,22,89)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
