"""Source-only prospective gain choices on actual current native W clone.

No live feature change, inference authority, held labels or external fit.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from slab import intervals,margins
from align import choose
from actual import load,score,dec
from ziwago.cortex.spiking_language import _update_projector
GAINS=(0.,.25,.5,1.)
def scale(x,a):
 y=np.asarray(x,np.float32).copy();y[384:512]*=np.float32(a);return y.astype(np.float64)
def run(path):
 h,W,probes,hist,arm,chain,wsha=load(path)
 K=sorted(probes);Q=np.stack([dec(probes[k]["feature"])for k in K]).astype(np.float64);y=np.array([probes[k]["target"]for k in K]);S=score(W,Q);m=margins(S,y);R=[]
 for j,k in enumerate(K):
  if int(k.split("-")[1])<2:continue
  old=np.flatnonzero(np.arange(len(K))!=j);x=hist[k]["x"].astype(np.float64);q=Q[j];g=hist[k]["g"];t=hist[k]["target"];assert t==y[j]
  cases={}
  for a in GAINS:
   xx=scale(x,a);qq=scale(q,a)
   # Actual represented FP32 local dot/CE recomputed at common
   # current W, not historical CE for a different forward map.
   logits=torch.from_numpy(xx.astype(np.float32))@W
   ee=-torch.softmax(logits,dim=0);ee[t]+=1.;e=ee.numpy().astype(np.float64)
   lo,hi,b,f=intervals(S[old],y[old],e,g);v,teacher,meta=choose(xx,qq,Q[old],lo,hi)
   if np.linalg.norm(v)>np.linalg.norm(x)+1e-8:raise ValueError("original native norm")
   pred=margins(S[old]+g*np.outer(Q[old]@v,e),y[old])
   own_before=float(margins(score(W,qq[None,:]),np.array([t]))[0]);teacher_before=float(margins(score(W,xx[None,:]),np.array([t]))[0])
   W2=W.clone();_update_projector(W2,torch.from_numpy(v.astype(np.float32)),ee,g,optimizer="sgd",weight_decay=0.)
   old_after=margins(score(W2,Q[old]),y[old]);own_after=float(margins(score(W2,qq[None,:]),np.array([t]))[0]);teacher_after=float(margins(score(W2,xx[None,:]),np.array([t]))[0]);del W2
   delta=float(np.max(np.abs(old_after-pred)));assert delta<3e-5
   pos=b>0;loss=int(np.sum(pos&(old_after<f-3e-5)));cross=int(np.sum(pos&(old_after<=0)));assert loss==0
   cases[str(a)]=dict(original_read_margin=float(m[j]),scaled_read_margin_before=own_before,after_read_margin=own_after,immediate_map_effect=own_before-float(m[j]),local_read_gain=own_after-own_before,teacher_margin_gain=teacher_after-teacher_before,old_floor_losses=loss,old_crossings=cross,norm_ratio=float(np.linalg.norm(v)/np.linalg.norm(x)),rounding_delta=delta)
  # This is a training-source-only local criterion; tie prefer
  # pre-existing gain 1 to avoid gratuitous source layout changes.
  selected=max(GAINS,key=lambda a:(cases[str(a)]["after_read_margin"],a))
  R.append(dict(source=k,selected_gain=selected,cases=cases))
 return dict(status="EXACT_CURRENT_W_CLONE_SOURCE_GAIN_FORECAST",raw_prefix_sha256=h,arm=arm,source_count=len(K),protected_current_positive=int((m>0).sum()),native_chain_updates=chain,actual_W_sha=wsha,candidates=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["candidates"];print({k:{m:sum(x["cases"][k][m]for x in R)for m in ("after_read_margin","immediate_map_effect","local_read_gain","teacher_margin_gain","old_floor_losses","old_crossings","norm_ratio")}for k in ("0.0","0.25","0.5","1.0")})
 print("selection",{a:sum(x["selected_gain"]==a for x in R)for a in GAINS}, "adaptive",sum(x["cases"][str(x["selected_gain"])]["after_read_margin"]for x in R), "initial",sum(x["cases"]["1.0"]["original_read_margin"]for x in R),flush=True)
if __name__=="__main__":main()
