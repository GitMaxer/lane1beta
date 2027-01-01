"""Actual source context held-out empirical uncertainty, no physical action."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from actual_loader import load,dec,score
from drift import pred
from slab import margins
from robust import bounds
def run(path):
 h,W,p,hist,arm,chain,wsha=load(path);K=sorted(p);Q=np.stack([dec(p[k]["feature"])for k in K]).astype(np.float64);X=np.stack([hist[k]["x"]for k in K]).astype(np.float64);y=np.array([p[k]["target"]for k in K]);ctx=np.array([int(k.split("-")[1])for k in K]);m=margins(score(W,Q),y);R=[]
 for mode in ("identity","mean","ridge1"):
  for c in range(4):
   test=ctx==c;train=~test;E=pred(X[train],Q[train],X[test],mode)
   residual=[]
   for d in range(4):
    if d==c:continue
    a=train&(ctx!=d);b=train&(ctx==d);assert a.sum()==18 and b.sum()==9
    residual.extend(np.linalg.norm(pred(X[a],Q[a],X[b],mode)-Q[b],axis=1).tolist())
   rad=max(residual);assert len(residual)==27
   for i,j in enumerate(np.flatnonzero(test)):
    delta=float(np.linalg.norm(E[i]-Q[j]));l,u=bounds(W.numpy(),E[i],int(y[j]),rad);covered=delta<=rad+1e-10
    sign=1 if l>.001 else -1 if u<-.001 else 0
    if covered:assert l-1e-10<=m[j]<=u+1e-10
    R.append(dict(mode=mode,source=K[j],held_source_context=c,radius=rad,actual_error=delta,empirical_covered=covered,lower=l,upper=u,actual_margin=float(m[j]),certified_sign=sign,incorrect_certified=bool(sign==1 and m[j]<0 or sign==-1 and m[j]>0)))
 summary={}
 for mode in ("identity","mean","ridge1"):
  a=[r for r in R if r["mode"]==mode];summary[mode]=dict(sources=len(a),empirical_covered=sum(r["empirical_covered"]for r in a),positive_cert=sum(r["certified_sign"]==1 for r in a),negative_cert=sum(r["certified_sign"]==-1 for r in a),wrong_cert=sum(r["incorrect_certified"]for r in a),radius_min=min(r["radius"]for r in a),radius_max=max(r["radius"]for r in a))
 return dict(status="EMPIRICAL_DRIFT_BOUND_DIAGNOSTIC",raw_prefix_sha256=h,arm=arm,actual_W_sha=wsha,chain_updates=chain,summary=summary,rows=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["summary"])
if __name__=="__main__":main()
