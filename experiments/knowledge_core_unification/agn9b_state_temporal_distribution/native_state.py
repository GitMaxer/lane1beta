"""AGN-9B susceptibility-conditioned receptor, native physical qualification.
Same fitted map and matched residual norm; compare static, causal expected
susceptibility, and shuffled susceptibility. No projection onto a decoder.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from scaled_owner import scaled_owner
from wide_source import WideSource
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_campaign import aggregate
import native_acquisition as na
from consolidation import Memory,propose
from pair_local import acquire_local
from contrast_credit import acquire_contrast
from context_guard import acquire_guarded
from homeostatic_gate import arm_gate
from state_conditioned_receptor import PolicyMap,scoped_state_readout
from native_consolidation import FIT,CAL,HELD,FP,CP,HP,NAMES

def run(seed,root,columns,neurons,device,quick=False):
 q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
 topo=[[int((cl.dendrite.mask==k).sum()) for k in range(7)] for cl in q.moe_cortex.columns]
 if any(min(x)==0 for x in topo):q.close();raise ValueError('empty native branch')
 q.to(device);src=WideSource(q,seed,root);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
 mem=[Memory.empty(neurons) for _ in range(columns)];base=[m.stable for m in mem];allp=[];results=[]
 fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP;hp=(5,17) if quick else HP
 try:
  for i,name in enumerate(NAMES):
   fit,pairs,_=na.panel(q,src,seed,w,mw,'agn-state-fit'+name,FIT[i],fp,dict(base=base),'base',collect=True);allp.append(fit)
   ds={'peer':acquire_local(pairs,mem,2,'peer'),'contrast':acquire_contrast(pairs,mem),'guard':acquire_guarded(pairs,mem)}
   specs=dict(base=base);norms={}
   for k,(delta,ev) in ds.items():
    maps=[propose(m,d,e['readiness'])[1] for m,d,e in zip(mem,delta,ev,strict=True)];norms[k]=[m.norm for m in maps]
    for policy in ('static','conditioned','shuffled'):
     specs[k+'_'+policy]=[PolicyMap(m,policy,seed+100*i+z) for z,m in enumerate(maps)]
   with scoped_state_readout():
    cal,_,_=na.panel(q,src,seed,w,mw,'agn-state-cal'+name,[CAL[i]],cp,specs,'base');allp.append(cal)
    ag=aggregate(cal);gates={k:arm_gate(cal,k) for k in specs if k!='base'}
    elig=[k for k,g in gates.items() if g['calibrated'] and k.endswith('_conditioned') and g['gain']>max(gates[k.replace('_conditioned','_static')]['gain'],gates[k.replace('_conditioned','_shuffled')]['gain'])+1e-12]
    picked=max(elig,key=lambda k:(gates[k]['gain'],k)) if elig else None
    a,b,_,_=HELD[i];held,_,_=na.panel(q,src,seed,w,mw,'agn-state-held'+name,[HELD[i],(a,b,29,30)],hp,specs,'base');allp.append(held)
   h=aggregate(held);results.append(dict(stage=name,source_evidence={k:v[1] for k,v in ds.items()},map_norms=norms,cal=ag,gates=gates,picked=picked,held=h,qualified=bool(picked and h[picked]['score']>max(h['base']['score'],h[picked.replace('_conditioned','_static')]['score'],h[picked.replace('_conditioned','_shuffled')]['score'])+1e-12)))
  if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:raise RuntimeError('state rollback')
  checks=[c for p in allp for r in p['rows'] for c in r['checks']];ticks=sum(p['ticks'] for p in allp)
  for p in allp:assert p['ticks']==p['history']+sum(4*len(r['metrics']) for r in p['rows'])+len(p['restored_physical'])
  return dict(version='AGN-state-v1',seed=seed,device=device,actual_device=str(q.moe_cortex.columns[0].pyr.noise.device),columns=columns,neurons=neurons,source_sha=src.table_sha,cue_sha=src.cue_sha,quick=quick,actual_ticks=ticks,checks={k:sum(c[k] for c in checks) for k in checks[0]},realized_margin_slots=sum(p['predictor_slots'] for p in allp),max_realized_margin_error=max(p['max_realized_margin_error'] for p in allp),results=results,phase_panels=allp,rollback=True,native_weights_unchanged=True,admitted_updates=0)
 finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA required')
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ('phase_panels','results')},allow_nan=False),flush=True)
