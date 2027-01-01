"""Actual native Y85 current W, exact endpoint-pruned versus dense debt."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from slab import intervals,margins
from align import choose
from actual import load,score,dec
from slack import interpolate as dense
from envelope import compile_debt,interpolate
def run(path):
 h,W,probes,hist,arm,chain,wsha=load(path)
 K=sorted(probes);Q=np.stack([dec(probes[k]["feature"])for k in K]).astype(np.float64);y=np.array([probes[k]["target"]for k in K]);S=score(W,Q);R=[]
 for j,k in enumerate(K):
  if int(k.split("-")[1])<2:continue
  old=np.flatnonzero(np.arange(len(K))!=j)
  x=hist[k]["x"].astype(np.float64);q=Q[j];e=hist[k]["e"].astype(np.float64);g=hist[k]["g"];t=hist[k]["target"];assert t==y[j]
  l,u,base,f=intervals(S[old],y[old],e,g);z,b,meta=choose(x,q,Q[old],l,u)
  args=(x,z,Q[old],S[old],y[old],e,g,f)
  fn,counts=compile_debt(*args);pos=base>0;err=0.
  for t in (0.,.01,.1,.25,.5,.75,.9,.99,1.):
   m=margins(S[old]+g*np.outer(Q[old]@((1-t)*z+t*x),e),y[old])
   d=float(np.maximum(f[pos]-m[pos],0.).sum());err=max(err,abs(d-fn(t)))
  assert err<1e-10
  cases=[]
  for frac in (0.,.25,.5,1.):
   now=time.perf_counter();a,am=dense(*args,frac);dt=time.perf_counter()-now
   now=time.perf_counter();b,bm=interpolate(*args,frac);bt=time.perf_counter()-now
   delta=float(np.max(np.abs(a-b)));assert delta<1e-9 and abs(am["actual_debt"]-bm["actual_debt"])<1e-9
   cases.append(dict(fraction=frac,dense_sec=dt,pruned_sec=bt,direction_max_delta=delta,debt_abs_delta=abs(am["actual_debt"]-bm["actual_debt"]),native_fraction=bm["native_fraction"]))
  R.append(dict(source=k,counts=counts,grid_max_error=err,cases=cases))
 return dict(status="EXACT_CURRENT_W_ENDPOINT_DEBT_PARITY",raw_prefix_sha256=h,arm=arm,source_count=len(K),native_chain_updates=chain,actual_W_sha=wsha,candidates=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["candidates"];c=[v for q in R for v in q["cases"]]
 print(dict(rival_lines=sum(q["counts"]["rival_lines"]for q in R),retained_lines=sum(q["counts"]["retained_lines"]for q in R),dense_sec=sum(q["dense_sec"]for q in c),pruned_sec=sum(q["pruned_sec"]for q in c),max_grid_error=max(q["grid_max_error"]for q in R),max_direction_delta=max(q["direction_max_delta"]for q in c)))
if __name__=="__main__":main()
