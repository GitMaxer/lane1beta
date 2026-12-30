import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
# qualified bounded Y85 loader, exact live W chain and actual source probes
from actual_loader import load,dec,score
from drift import pred
from slab import margins
MODES=("identity","mean","ridge01","ridge1")
def run(path):
 h,W,probes,hist,arm,chain,wsha=load(path);K=sorted(probes);Q=np.stack([dec(probes[k]["feature"])for k in K]).astype(np.float64);X=np.stack([hist[k]["x"]for k in K]).astype(np.float64);y=np.array([probes[k]["target"]for k in K]);ctx=np.array([int(k.split("-")[1])for k in K]);actual=margins(score(W,Q),y);R=[]
 for mode in MODES:
  for c in range(4):
   test=ctx==c;train=~test;assert test.sum()==9 and train.sum()==27
   E=pred(X[train],Q[train],X[test],mode);z=margins(score(W,E),y[test]);delta=np.linalg.norm(E-Q[test],axis=1);norm=np.linalg.norm(E,axis=1)*np.linalg.norm(Q[test],axis=1);cos=np.sum(E*Q[test],axis=1)/np.maximum(norm,1e-30)
   for i,j in enumerate(np.flatnonzero(test)):
    R.append(dict(mode=mode,held_source_context=c,source=K[j],predicted_margin=float(z[i]),actual_margin=float(actual[j]),delta_norm=float(delta[i]),cosine=float(cos[i]),robust_wrong_sign=bool(z[i]>.001 and actual[j]<-.001 or z[i]<-.001 and actual[j]>.001)))
 summary={}
 for mode in MODES:
  A=[r for r in R if r["mode"]==mode];summary[mode]=dict(sources=len(A),mean_delta_norm=float(np.mean([r["delta_norm"]for r in A])),mean_cosine=float(np.mean([r["cosine"]for r in A])),mean_abs_margin_error=float(np.mean([abs(r["predicted_margin"]-r["actual_margin"])for r in A])),robust_wrong_sign=sum(r["robust_wrong_sign"]for r in A))
 return dict(status="DETACHED_SOURCE_GEOMETRY_FORECAST_ONLY",raw_prefix_sha256=h,arm=arm,actual_W_sha=wsha,chain_updates=chain,summary=summary,rows=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["summary"])
if __name__=="__main__":main()
