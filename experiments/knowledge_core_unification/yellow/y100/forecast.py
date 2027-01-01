"""Actual Y85 common-time full W clone: relaxed read-preserving teacher tradeoff."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from slab import intervals,margins
from actual import load,score,dec
from tradeoff import choose
from ziwago.cortex.spiking_language import _update_projector
def run(path):
 h,W,probes,hist,arm,chain,wsha=load(path)
 K=sorted(probes);Q=np.stack([dec(probes[k]["feature"])for k in K]).astype(np.float64);y=np.array([probes[k]["target"]for k in K]);S=score(W,Q);m=margins(S,y);R=[]
 for j,k in enumerate(K):
  if int(k.split("-")[1])<2:continue
  old=np.flatnonzero(np.arange(len(K))!=j)
  x=hist[k]["x"].astype(np.float64);q=Q[j];e=hist[k]["e"].astype(np.float64);g=hist[k]["g"];t=hist[k]["target"];assert t==y[j]
  l,u,base,f=intervals(S[old],y[old],e,g);T=score(W,x[None,:]);tm=float(margins(T,np.array([t]))[0]);cases={}
  for floor in (.001,.01,.025,.05):
   v,z,rec=choose(x,q,Q[old],S[old],y[old],e,g,floor)
   pred=margins(S+g*np.outer(Q@v,e),y)
   W2=W.clone();_update_projector(W2,torch.from_numpy(v.astype(np.float32)),torch.from_numpy(e.astype(np.float32)),g,optimizer="sgd",weight_decay=0.)
   a=margins(score(W2,Q),y);ta=float(margins(score(W2,x[None,:]),np.array([t]))[0]);del W2
   delta=float(np.max(np.abs(a-pred)));assert delta<3e-5
   pos=base>0;f2=np.clip(base,0.,floor)
   baseline=margins(S+g*np.outer(Q@z,e),y)[j]-m[j]
   assert a[j]-m[j]>=baseline-3e-5
   cases[str(floor)]=dict(original_floor_losses=int(np.sum((base>0)&(a[old]<f-3e-5))),survival_floor_losses=int(np.sum((base>0)&(a[old]<f2-3e-5))),other_crossings=int(np.sum((base>0)&(a[old]<=0))),current_read_margin_gain=float(a[j]-m[j]),strict_baseline_read_gain=float(baseline),teacher_margin_gain=ta-tm,native_direction_cos=float(x@v/(np.linalg.norm(x)*max(np.linalg.norm(v),1e-30))),norm_ratio=float(np.linalg.norm(v)/np.linalg.norm(x)),rounding_delta=delta,solver=rec)
  R.append(dict(source=k,cases=cases))
 return dict(status="EXACT_CURRENT_W_CLONE_READ_PRESERVING_FORECAST",raw_prefix_sha256=h,arm=arm,source_count=len(K),protected_current_positive=int((m>0).sum()),native_chain_updates=chain,actual_W_sha=wsha,candidates=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["candidates"];print({k:{m:sum(x["cases"][k][m]for x in R)for m in ("original_floor_losses","survival_floor_losses","other_crossings","current_read_margin_gain","teacher_margin_gain","native_direction_cos","norm_ratio")}for k in ("0.001","0.01","0.025","0.05")})
if __name__=="__main__":main()
