"""Forecast-guided acquisition of local shadow affinity versus uniform FIT.
Same number of actual FIT cases and same gradient step budget; selector frozen
from independent owners and no HELD input. Down-match terminal residual norms
per zone before native held reads; matched permutation shams for each map.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import expanded_owner,ExpandedSource,CAL,HELD
from phase_scan import _checkpoint,_native_sha
from plasticity_scan import collect,eval_panel
from local_plasticity import train,softprob,permuted
from forecast_fit import selectors
from blue_contact_native.upstream.native_adapter import digest
TEST=(1,13,22,55,89,144,177,200)

def fit_one(pairs,alpha,steps=20):
    out=[];reports=[]
    for z,x in enumerate(alpha):
        pa=[(a,b) for flag,a,b in pairs[z] if flag];pb=[(a,b) for flag,a,b in pairs[z] if not flag]
        a,ar=train(pa,x,torch.zeros_like(x),steps=steps)
        with torch.no_grad():protected=[(r,softprob(r,a).detach().clone()) for a0,b0 in pa for r in (a0,b0)]
        b,br=train(pb,x,a,steps=steps,protected=protected,penalty=.75);out.append(b);reports.append(dict(zone=z,A=ar,B=br,pairs_A=len(pa),pairs_B=len(pb)))
    return out,reports

def run(seed,root,model,probe):
    if seed in model['train_seeds'] or probe['seed']!=seed:raise ValueError('owner leakage')
    q=expanded_owner(seed,root);src=ExpandedSource(q,seed);w=_native_sha(q);initial=_checkpoint(q)
    try:
      if probe['source_sha']!=src.table_sha or probe['weight_sha']!=w:raise RuntimeError('source owner mismatch')
      sel=selectors(model,probe);active_ph=sel['forecast'];uniform_ph=sel['uniform'];
      if len(active_ph)!=len(uniform_ph):raise ValueError('FIT read budget mismatch')
      a,ca=collect(q,src,seed,w,active_ph);u,cu=collect(q,src,seed,w,uniform_ph);alpha=[c.dendrite.alpha.detach().clone().double() for c in q.moe_cortex.columns]
      am,ar=fit_one(a,alpha);um,ur=fit_one(u,alpha);norms=[];aa=[];uu=[];sa=[];su=[]
      for z,x,y in zip(range(len(alpha)),am,um,strict=True):
        nx,ny=float(torch.linalg.vector_norm(x)),float(torch.linalg.vector_norm(y));n=min(nx,ny);x=x*(n/max(nx,1e-30));y=y*(n/max(ny,1e-30));aa.append(x);uu.append(y);sa.append(permuted(x,seed+30000+z));su.append(permuted(y,seed+30000+z));norms.append(dict(zone=z,active_original=nx,uniform_original=ny,matched=n,active_digest=digest(x.numpy()),uniform_digest=digest(y.numpy())))
      maps=dict(fixed=[torch.zeros_like(x) for x in alpha],active=aa,uniform=uu,active_sham=sa,uniform_sham=su)
      c=eval_panel(q,src,seed,w,TEST,CAL,maps,'CAL_SOURCE');h=eval_panel(q,src,seed,w,TEST,HELD,maps,'HELD_SOURCE');
      if _checkpoint(q)!=initial or _native_sha(q)!=w:raise RuntimeError('full rollback')
      return dict(seed=seed,source_sha=src.table_sha,cue_sha=src.cue_sha,weight_sha=w,actual_ticks=ca['ticks']+cu['ticks']+c['actual_ticks']+h['actual_ticks'],selection=dict(active=active_ph,uniform=uniform_ph),collection=dict(active=ca,uniform=cu),learning=dict(active=ar,uniform=ur),matched_norms=norms,campaigns=[c,h])
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--probe',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),json.loads(a.model.read_text()),json.loads(a.probe.read_text()));a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
